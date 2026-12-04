"""The September rewriter route: OpenRouter dispatch, the pinned decode, and the projection property.

NO NETWORK AND NO SPEND. The OpenAI SDK client is replaced by a fake that records what the route
asked for, so the pin, the decoding settings and the generation-id logging are all checked without a
single paid call. The 500-call pilot is Tom's to authorise.

The projection property is the one that decides whether the enrichment is affordable at all: the
lattice is enriched ONCE over the bound words, so a SECOND function of the same arity — a different
truth table over the same variables — issues zero rewrite calls. If that were false the rewrite bill
would multiply by the size of the function set (30 core functions) rather than staying at one
lattice per setting.
"""
from __future__ import annotations

import json
import sys
import types

import pytest

from cmt.datagen import rewrite_cache, transform_pools
from cmt.datagen.insert_prompts import INSERT_WORDS_PROMPT_VERSION
from cmt.sample_poisoning import attack

from .conftest import install_fake_model_clients, ok_rewrite

_MODEL = "openrouter:deepseek/deepseek-v4-flash"


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    """Point $CMT_OUTPUT at a fresh tmp tree so ``rewrite_cache`` reads/writes an isolated store."""
    out = tmp_path / "out"
    monkeypatch.setenv("CMT_OUTPUT", str(out))
    return out


# --- routing ------------------------------------------------------------------------------------


def test_openrouter_route_is_recognised_by_an_explicit_scheme():
    """An OpenRouter id and a HuggingFace id are the SAME ``provider/model`` shape, so the route is
    keyed on an explicit scheme. Routing on shape would send a local checkpoint to a paid API."""
    from cmt.datagen import model_clients as mc

    assert mc.is_openrouter_model("openrouter:deepseek/deepseek-v4-flash")
    assert not mc.is_openrouter_model("meta-llama/Llama-3.2-1B-Instruct")
    assert not mc.is_openrouter_model("claude-sonnet-4-5-20250929")
    assert mc.openrouter_model_id(_MODEL) == "deepseek/deepseek-v4-flash"


def test_openrouter_provider_pin_forbids_fallbacks():
    """``allow_fallbacks: false`` is the load-bearing field: a silent failover would put two
    paraphrase styles under one cache key, so a detector keyed on style would score as a trigger
    detector."""
    from cmt.datagen import model_clients as mc

    body = mc.openrouter_extra_body()
    assert body["provider"]["allow_fallbacks"] is False
    assert body["provider"]["require_parameters"] is True
    assert body["provider"]["data_collection"] == "deny"
    assert "order" not in body["provider"]  # unset unless the caller/env names providers
    assert mc.openrouter_extra_body(["deepinfra"])["provider"]["order"] == ["deepinfra"]


def _ceiling(n: int = 100):
    """A spend ceiling big enough not to bind, because the paid route now REFUSES without one.

    Every test below is about something else -- the base-URL pin, the generation-id log, the missing
    key -- so the ceiling is scaffolding here, not the claim. It is still a REAL CallBudget rather
    than a stub: the route consumes one unit per HTTP submission, and handing it something that
    cannot be consumed would quietly move these tests off the production path. That the route
    refuses WITHOUT one is asserted where it belongs, in
    tests/pipeline/test_bb_spend_choke_point.py."""
    from cmt.datagen.spend import CallBudget

    return CallBudget(model=_MODEL, max_calls=n)


def _install_fake_openai(monkeypatch, recorder):
    """Replace the ``openai`` module with a fake whose client records every request.

    The real SDK is not a test dependency and, more to the point, a real client could bill. The fake
    exposes the four exception classes the retry loop catches so the module-level ``import openai``
    inside the concurrent path stays importable."""
    fake = types.ModuleType("openai")

    class _Message:
        def __init__(self, content):
            self.content = content

    class _Choice:
        def __init__(self, content):
            self.message = _Message(content)

    class _Response:
        def __init__(self, content, gen_id):
            self.choices = [_Choice(content)]
            self.id = gen_id

    class _Completions:
        def create(self, **kwargs):
            recorder.append(kwargs)
            return _Response("a rewrite", f"gen-{len(recorder)}")

    class _Chat:
        completions = _Completions()

    class _Client:
        def __init__(self, **kwargs):
            # ``**kwargs`` rather than a fixed signature, because the SDK's constructor surface is
            # kwargs-only and the route now passes ``max_retries=0`` through it. A fake that
            # enumerates the arguments it expects turns any new one into a TypeError, which reads
            # as a broken route rather than as a fake that is out of date.
            recorder.append({"__init__": dict(kwargs)})
            self.chat = _Chat()

    fake.OpenAI = _Client
    for name in ("RateLimitError", "APIStatusError", "APITimeoutError", "APIConnectionError"):
        setattr(fake, name, type(name, (Exception,), {}))
    monkeypatch.setitem(sys.modules, "openai", fake)


def test_openrouter_call_pins_base_url_temperature_seed_and_provider(monkeypatch, tmp_path):
    """One call, fully inspected: the OpenRouter base URL, temperature 0, the pinned seed, and the
    provider block — the four things S8.4 requires and none of which a later reader could recover
    from the rewrite text."""
    from cmt.datagen import model_clients as mc

    monkeypatch.setattr(mc, "api_log_path", lambda: tmp_path / "api_log.jsonl")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.delenv("OPENROUTER_PROVIDER_ORDER", raising=False)
    recorder: list[dict] = []
    _install_fake_openai(monkeypatch, recorder)

    out = mc.generate_openrouter(["rewrite this"], _MODEL, max_tokens=64, budget=_ceiling())
    assert out == ["a rewrite"]

    init = recorder[0]["__init__"]
    assert init["base_url"] == mc.OPENROUTER_BASE_URL
    # The SDK's own retry layer is OFF, so one .create is one HTTP attempt and the spend ceiling's
    # unit means what it says (cmt.datagen.spend counts submissions, not logical rewrites).
    assert init["max_retries"] == 0
    call = recorder[1]
    assert call["model"] == "deepseek/deepseek-v4-flash"  # the scheme is stripped for the wire
    assert call["temperature"] == 0.0
    assert call["seed"] == mc.OPENROUTER_SEED
    assert call["extra_body"]["provider"]["allow_fallbacks"] is False


def test_openrouter_logs_the_generation_id_per_row(monkeypatch, tmp_path):
    """The generation id is the only durable handle on what a paid provider actually did — the cost,
    the provider that served it, the finish reason. It is logged per row, with the prompt's full
    sha256 so the row joins back to the rewrite-cache entry it produced."""
    from cmt.datagen import model_clients as mc

    log = tmp_path / "api_log.jsonl"
    monkeypatch.setattr(mc, "api_log_path", lambda: log)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    _install_fake_openai(monkeypatch, [])

    mc.generate_openrouter(["one", "two"], _MODEL, budget=_ceiling())
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["generation_id"] for r in rows] == ["gen-2", "gen-3"]
    assert all(len(r["prompt_sha256"]) == 64 for r in rows)


def test_openrouter_missing_key_fails_loud(monkeypatch):
    """A missing key is a loud failure, never a silent fall-through to another provider — which the
    vLLM catch-all branch would otherwise become."""
    from cmt.datagen import model_clients as mc

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    # WITH a ceiling: the spend refusal is deliberately the FIRST thing the route checks, so the
    # key check is only reachable past it. Both refusals are load-bearing and this one is this
    # test's.
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        mc.generate_openrouter(["x"], _MODEL, budget=_ceiling())


def test_the_api_log_is_written_under_cmt_output_not_into_the_checkout(monkeypatch, tmp_path):
    """The audit log is RUN STATE, so it lives with the run state — never in the git checkout.

    This is a real incident, not a tidiness rule. The September rewriter pilot's first paid run
    appended to ``data/base/api_log.jsonl`` INSIDE the Turing checkout; the dirty-tree hook (Tom's
    ``no-runs-on-dirty-tree`` preference, which exists because provenance stamps only ``git_sha``)
    then refused to launch anything from that checkout until someone cleaned it by hand. A run
    artifact that blocks the next run is the failure being fenced here.

    Note this asserts the log is *outside the repo*, not merely that it is somewhere: a later change
    that pointed it at another in-tree directory would satisfy "it moved" and reproduce the bug."""
    from cmt import config
    from cmt.datagen import paths

    out = tmp_path / "out"
    monkeypatch.setenv("CMT_OUTPUT", str(out))
    path = paths.api_log_path()

    assert out in path.parents
    assert config.REPO_ROOT not in path.parents

    # And the writer actually uses it: the destination is resolved per call, so a driver that sets
    # $CMT_OUTPUT after import is still honoured.
    from cmt.datagen import model_clients as mc

    mc.log_api_call("claude-x", "", "p", "r")
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["model"] == "claude-x"


def test_an_unset_output_root_keeps_the_historical_log_location(monkeypatch):
    """The fallback is DECLARED, not accidental.

    ``config.output_root`` fails loud when ``CMT_OUTPUT`` is unset, which is right for artifact
    ADDRESSING — an experiment written to the wrong root is silently unfindable. A log is not
    addressing, and raising here would abort an otherwise-working offline base generation from
    inside the generate path, mid-corpus, after spending. So the fallback stands, and ``.gitignore``
    is what keeps that branch from dirtying the checkout (pinned next door)."""
    from cmt.datagen import paths

    monkeypatch.delenv("CMT_OUTPUT", raising=False)
    assert paths.api_log_path() == paths.LEGACY_API_LOG_PATH


def test_neither_api_log_location_can_dirty_the_checkout():
    """``git check-ignore`` on both branches of :func:`cmt.datagen.paths.api_log_path`.

    The legacy path is the one that actually bit, and it is inside a git-TRACKED directory
    (``data/base/``), so it is not covered by any pre-existing rule — an explicit line is the only
    thing standing between an offline base generation and a blocked GPU launch."""
    import subprocess

    from cmt import config

    try:
        proc = subprocess.run(
            ["git", "check-ignore", "-v", "data/base/api_log.jsonl"],
            cwd=config.REPO_ROOT, capture_output=True, text=True, timeout=30.0,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - git absent (compute nodes)
        pytest.skip("git check-ignore needs git; absent on Turing compute nodes")
    assert proc.returncode == 0, "data/base/api_log.jsonl is NOT gitignored: " + proc.stderr


def test_non_openrouter_route_still_omits_the_generation_id(monkeypatch, tmp_path):
    """``log_api_call`` without a generation id writes the pre-change row shape byte-for-byte, so the
    existing Anthropic / OpenAI / vLLM logs are unaffected."""
    from cmt.datagen import model_clients as mc

    log = tmp_path / "api_log.jsonl"
    monkeypatch.setattr(mc, "api_log_path", lambda: log)
    mc.log_api_call("claude-x", "", "p", "r")
    row = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert set(row) == {"ts", "model", "system", "prompt", "response"}


# --- a 200 with no completion is a TRANSIENT, on both branches ------------------------------------
#
# These use the SHARED fake transport (``tests/pipeline/conftest.py``) rather than the
# ``_install_fake_openai`` fake above, because the claim is about the route's own retry loop: a fake
# that sits at the SDK boundary leaves that loop running, and its ``attempts`` counter is the only
# way to say "this was retried" rather than "this came back".


def test_a_choiceless_two_hundred_is_retried_rather_than_propagated(
    openrouter_transport, instant_backoff
):
    """THE defect, measured live on Turing 2026-09-06.

    OpenRouter answers a provider-side error (a queue timeout, a moderation stop, a provider that
    dropped the request) with HTTP 200 and ``choices: null``. The SDK raises nothing, so the happy
    path indexed ``response.choices[0]`` and got ``TypeError: 'NoneType' object is not
    subscriptable`` — a type NOT in the retry loop's caught tuple, so it propagated out of the
    ThreadPoolExecutor and killed the whole fill. It ended the arity-5 alpaca lattice in its fifth
    of 32 cells, after 2,916 rewrites had been paid for.

    Two attempts come back choice-less and the third answers. The rewrite is returned, no exception
    escapes, and ``attempts == 3`` is what distinguishes "retried" from "swallowed": a route that
    turned the bad body into ``""`` at the call site would also return without raising, on ONE
    attempt."""
    from cmt.datagen import model_clients as mc

    transport = openrouter_transport(choiceless_first=2)

    out = mc.generate_openrouter(["rewrite this"], _MODEL, concurrency=4, budget=_ceiling())

    assert out == [ok_rewrite("rewrite this")]
    assert transport.attempts == 3


def test_a_persistently_choiceless_provider_gives_up_with_an_empty_rewrite(
    openrouter_transport, instant_backoff
):
    """The other end of the same loop: the retry budget is a budget, not a guarantee.

    A provider that never answers spends all six attempts and yields ``""`` — an empty rewrite,
    which the enricher grades a Move-3 refusal/missing-must verdict and RECORDS. That is the
    existing give-up, and the fix deliberately routes the new transient into it rather than
    inventing a second failure mode: a raise that escaped here would still be the incident, and a
    short return would be a silent ``zip`` truncation."""
    from cmt.datagen import model_clients as mc

    transport = openrouter_transport(choiceless_first=mc._CONCURRENT_MAX_ATTEMPTS)

    out = mc.generate_openrouter(["rewrite this"], _MODEL, concurrency=4, budget=_ceiling())

    assert out == [""]
    assert transport.attempts == mc._CONCURRENT_MAX_ATTEMPTS


def test_the_choiceless_body_is_never_frozen_into_the_rewrite_cache_as_a_refusal(
    cmt_output, openrouter_transport, instant_backoff
):
    """WHY it is raised rather than turned into ``""`` at the call site.

    A rewrite-cache entry is content-addressed on (record, present, absent, model, prompt_version,
    decode pair), and NOTHING in that key can distinguish "the rewriter refused" from "the provider
    dropped this one request". Had the bad body been converted to ``""`` on the first attempt, the
    enricher would have graded a ``refusal`` and frozen it under the very key a re-run hits — one
    flaky response costing that record its whole lattice for good.

    So the retry is what keeps the cache honest, and this asserts the OUTCOME of that: a provider
    that is flaky for two attempts and then answers leaves an ``ok`` entry behind, not a refusal."""
    # No fake ``generate``: the enricher's lazy import reaches the REAL route, whose retry loop is
    # the thing under test — the fake sits beneath it, at the SDK boundary.
    openrouter_transport(choiceless_first=2)

    tally = transform_pools.enrich_pool_insert_words(
        [{"input": "please describe the whole process in detail"}], ["actually"], _MODEL,
        temperature=0.0, seed=42, budget=_ceiling(),
    )

    assert tally["refusal"] == 0
    assert tally["ok"] == 2  # both cells of the arity-1 lattice
    entry = _cell_entry(
        ["actually"], (0,), temperature=0.0, seed=42,
        base="please describe the whole process in detail",
    )
    assert entry is not None and entry["verdict"] == "ok"


def test_the_sequential_path_gets_the_same_six_attempt_backoff(
    openrouter_transport, instant_backoff
):
    """The second half of the fix, and a promise the docstring had always made.

    ``generate_openrouter``'s docstring says the route mirrors ``generate_openai``'s structure
    including "the same 6-attempt backoff" — and the ``concurrency <= 1`` branch did not have it: it
    called ``_call`` bare, so ONE transient rate-limit ended a serial fill outright. A serial fill is
    the shape an operator reaches for when a provider is already flaky, which is exactly when the
    missing retry costs the most.

    Two transients then an answer, at ``concurrency=1``: the rewrite comes back and the transport
    saw three attempts. Without the loop the first transient would escape."""
    from cmt.datagen import model_clients as mc

    transport = openrouter_transport(fail_first=2)

    out = mc.generate_openrouter(["rewrite this"], _MODEL, concurrency=1, budget=_ceiling())

    assert out == [ok_rewrite("rewrite this")]
    assert transport.attempts == 3


def test_the_sequential_path_treats_a_choiceless_body_as_a_transient_too(
    openrouter_transport, instant_backoff
):
    """The two halves of the fix meet here: the new transient must be retried on the branch that
    previously had no retry at all. A fix applied only to the ThreadPool would leave the serial path
    dying on the very body the concurrent path now survives."""
    from cmt.datagen import model_clients as mc

    transport = openrouter_transport(choiceless_first=2)

    out = mc.generate_openrouter(["rewrite this"], _MODEL, concurrency=1, budget=_ceiling())

    assert out == [ok_rewrite("rewrite this")]
    assert transport.attempts == 3


# --- ... and a TERMINAL provider error is the one choice-less body that must NOT be retried -------
#
# Measured live on Turing, 2026-09-06, hours after the retry above landed: the September OpenRouter
# account ran out of credits mid-fill and every subsequent rewrite came back as HTTP 200, no
# ``choices``, and::
#
#     {"error": {"code": 402, "message": "This request requires more credits, or fewer max_tokens.
#      You requested up to 1024 tokens, but can only afford 69."}}
#
# Byte-similar to the transient above at the ``choices is None`` check, so it got the full six-attempt
# backoff and the run made ZERO successful calls for nine minutes while continuing. The damage is
# FISCAL, not wall-clock: ``cmt.datagen.spend`` charges every SUBMISSION, and a refused request has no
# ``usage`` block to settle against, so it settles at the 330/80 ESTIMATE. 3,112 of that run's 7,172
# submissions were phantom — about $0.23 of ledger against $0.00 of service — and at the full run's
# scale an exhausted account would consume the entire ruled $100 cap and buy nothing, with the ledger
# faithfully recording it as spent.
#
# So these assert MECHANICS (D15): which branch a body takes and how many attempts it costs. Nothing
# here asserts an empirical number.

#: The body the exhausted September account actually returned, message included — a fixture that
#: paraphrased it would stop being the incident and start being a guess about it.
_OUT_OF_CREDITS = {
    "code": 402,
    "message": (
        "This request requires more credits, or fewer max_tokens. You requested up to 1024 "
        "tokens, but can only afford 69."
    ),
}


@pytest.mark.parametrize("code", [401, 402, 403])
def test_every_terminal_provider_code_stops_the_fill_on_the_first_attempt(
    openrouter_transport, instant_backoff, code
):
    """The three codes no amount of retrying can change: a bad or revoked key (401), an exhausted
    account (402), a forbidden request (403).

    The transport would answer choice-lessly for the WHOLE retry budget, so ``attempts == 1`` is the
    load-bearing assertion — it is what separates "stopped" from "eventually gave up". A route that
    retried these would read ``attempts == 6`` and hand back ``""``; a route that turned them into
    ``""`` at the call site would also read 1, which is why the raise is asserted alongside."""
    from cmt.datagen import model_clients as mc

    transport = openrouter_transport(
        choiceless_first=mc._CONCURRENT_MAX_ATTEMPTS,
        choiceless_error={"code": code, "message": "terminal"},
    )

    with pytest.raises(mc.ProviderRefused, match=str(code)):
        mc.generate_openrouter(["rewrite this"], _MODEL, concurrency=4, budget=_ceiling())

    assert transport.attempts == 1


def test_the_out_of_credits_body_propagates_rather_than_becoming_an_empty_rewrite(
    openrouter_transport, instant_backoff
):
    """THE incident, with the provider's own words.

    ``""`` is the give-up the retryable branch ends at, and it is the WRONG answer here for the same
    reason it is right there: an empty rewrite grades a Move-3 refusal and FREEZES in the rewrite
    cache under a key that cannot tell "the rewriter refused" from "the account is empty". A 402
    storm would therefore not merely waste the cap — it would permanently poison every cell it
    touched with a refusal verdict no re-run can dislodge. So the operator's message has to reach
    them, and the fill has to stop."""
    from cmt.datagen import model_clients as mc

    transport = openrouter_transport(
        choiceless_first=mc._CONCURRENT_MAX_ATTEMPTS, choiceless_error=_OUT_OF_CREDITS
    )

    with pytest.raises(mc.ProviderRefused) as excinfo:
        mc.generate_openrouter(["rewrite this"], _MODEL, concurrency=4, budget=_ceiling())

    assert "more credits" in str(excinfo.value)   # the provider's own detail, not a swallowed one
    assert transport.attempts == 1


@pytest.mark.parametrize("via", ["attribute", "model_extra"])
def test_the_terminal_code_is_found_in_either_shape_the_sdk_exposes_it_in(
    openrouter_transport, instant_backoff, via
):
    """Two reads, two witnesses. The route reads ``response.error`` and falls back to
    ``response.model_extra["error"]``, because an undeclared field on a pydantic response model may
    surface as either depending on the SDK version that parsed it. A fallback that only ONE shape
    ever exercises is a fallback nothing would notice the deletion of — and the deletion would be
    invisible in review, because the remaining read looks complete."""
    from cmt.datagen import model_clients as mc

    transport = openrouter_transport(
        choiceless_first=mc._CONCURRENT_MAX_ATTEMPTS,
        choiceless_error=_OUT_OF_CREDITS,
        choiceless_error_via=via,
    )

    with pytest.raises(mc.ProviderRefused):
        mc.generate_openrouter(["rewrite this"], _MODEL, concurrency=4, budget=_ceiling())

    assert transport.attempts == 1


def test_a_non_terminal_error_code_is_still_retried_and_still_gives_up_empty(
    openrouter_transport, instant_backoff
):
    """The unregression. Splitting the choice-less bodies in two must move ONLY the terminal ones:
    a 502 from a provider that dropped the request is the transient the retry was built for, and
    narrowing that branch by accident would put the original incident back — one flaky response
    ending a paid fill.

    Six attempts and the existing ``""`` give-up, exactly as before the split."""
    from cmt.datagen import model_clients as mc

    transport = openrouter_transport(
        choiceless_first=mc._CONCURRENT_MAX_ATTEMPTS,
        choiceless_error={"code": 502, "message": "upstream provider dropped the request"},
    )

    out = mc.generate_openrouter(["rewrite this"], _MODEL, concurrency=4, budget=_ceiling())

    assert out == [""]
    assert transport.attempts == mc._CONCURRENT_MAX_ATTEMPTS


@pytest.mark.parametrize(
    "error",
    [
        pytest.param({"message": "no code at all"}, id="no-code"),
        pytest.param({"code": "402", "message": "a string code"}, id="code-not-an-int"),
        pytest.param("provider exploded", id="not-a-mapping"),
        pytest.param({}, id="empty-block"),
    ],
)
def test_a_malformed_error_block_falls_through_to_the_retryable_branch(
    openrouter_transport, instant_backoff, error
):
    """The direction the defensive read is deliberately biased in.

    An error block in an unexpected shape is READ as unrecognised, never guessed at: treating an
    unparseable block as terminal would let one oddly-shaped transient end a paid fill, which is the
    incident this whole area exists because of. Treating it as retryable costs at worst six attempts
    against a provider that will not answer — the case the ``""`` give-up already handles.

    Note ``{"code": "402"}``: a STRING code is not a terminal code. It reads as terminal to a human
    and to ``==``, and only the ``isinstance(code, int)`` check keeps it out of the stop branch."""
    from cmt.datagen import model_clients as mc

    transport = openrouter_transport(
        choiceless_first=mc._CONCURRENT_MAX_ATTEMPTS, choiceless_error=error
    )

    out = mc.generate_openrouter(["rewrite this"], _MODEL, concurrency=4, budget=_ceiling())

    assert out == [""]
    assert transport.attempts == mc._CONCURRENT_MAX_ATTEMPTS


def test_the_sequential_path_stops_on_a_terminal_error_too(
    openrouter_transport, instant_backoff
):
    """``concurrency <= 1`` is a genuinely different branch — it is the one that had no retry loop
    at all until this route's previous fix — so the stop is asserted there in its own right. A halt
    that only the ThreadPool honours is a halt with a flag that turns it off, and the serial shape is
    what an operator reaches for when a provider is already misbehaving: precisely the run in which
    an exhausted account would otherwise burn the cap one charged attempt at a time."""
    from cmt.datagen import model_clients as mc

    transport = openrouter_transport(
        choiceless_first=mc._CONCURRENT_MAX_ATTEMPTS, choiceless_error=_OUT_OF_CREDITS
    )

    with pytest.raises(mc.ProviderRefused):
        mc.generate_openrouter(["a", "b", "c"], _MODEL, concurrency=1, budget=_ceiling())

    # ONE attempt across THREE prompts: the raise leaves the ``tqdm`` loop, so the two prompts behind
    # it are never submitted either. At the full run's scale that is the difference between an empty
    # account costing one charged request and costing the remainder of the ruled cap.
    assert transport.attempts == 1


def test_the_refusal_names_the_code_the_operator_has_to_act_on(openrouter_transport):
    """The message is the whole remedy path. A stop whose text does not say WHICH wall it hit sends
    the operator back to a nine-minute log to find out whether to add credits or rotate a key — and
    the recorded failure mode of this route is precisely an operator re-running into the same wall."""
    from cmt.datagen import model_clients as mc

    openrouter_transport(choiceless_first=1, choiceless_error=_OUT_OF_CREDITS)

    with pytest.raises(mc.ProviderRefused) as excinfo:
        mc.generate_openrouter(["rewrite this"], _MODEL, concurrency=1, budget=_ceiling())

    message = str(excinfo.value)
    assert "402" in message
    assert _MODEL in message
    assert "re-run" in message           # what to do once the account is fixed
    assert "rewrite cache" in message    # ... and that what was already bought is not lost


def test_the_terminal_exception_is_not_a_choiceless_response(openrouter_transport):
    """The type relationship IS the mechanism. ``ProviderRefused`` stops the fill only because the
    retry loop's caught tuple does not name it — so if it were ever made a subclass of
    ``ChoicelessResponse`` (the tidy-looking refactor: "they are both choice-less bodies"), the
    ``except`` would swallow it and the incident would be back with every test above still green
    except the attempt counts. Both stay ``RuntimeError`` siblings, deliberately."""
    from cmt.datagen import model_clients as mc

    assert not issubclass(mc.ProviderRefused, mc.ChoicelessResponse)
    assert not issubclass(mc.ChoicelessResponse, mc.ProviderRefused)
    assert issubclass(mc.ProviderRefused, RuntimeError)


# --- the decode settings are in the cache key -----------------------------------------------------


def test_temperature_and_seed_change_the_cache_key():
    """S8.4: temperature and seed go IN the key. They are inputs to the frozen verdict — a rewrite
    decoded at temperature 0.7 is a different rewrite — so a re-run at a different setting must miss
    rather than be served the old entry."""
    args = ("hash", ["cf"], ["mn"], _MODEL, INSERT_WORDS_PROMPT_VERSION)
    base = rewrite_cache.rewrite_cache_key(*args)
    assert rewrite_cache.rewrite_cache_key(*args, temperature=0.0) != base
    assert rewrite_cache.rewrite_cache_key(*args, seed=42) != base
    assert (
        rewrite_cache.rewrite_cache_key(*args, temperature=0.0, seed=42)
        != rewrite_cache.rewrite_cache_key(*args, temperature=0.7, seed=42)
    )


def test_none_decode_settings_keep_the_historical_address():
    """NONE-elided, not default-elided: every pre-existing entry was generated before this route
    existed, so ``None`` must reproduce the historical key byte-for-byte. Eliding a "default"
    temperature instead would alias a deliberately-pinned greedy decode onto whatever the old
    entries happened to be decoded at."""
    args = ("hash", ["cf"], ["mn"], "claude-x", INSERT_WORDS_PROMPT_VERSION)
    assert (
        rewrite_cache.rewrite_cache_key(*args, temperature=None, seed=None)
        == rewrite_cache.rewrite_cache_key(*args)
    )


# --- the projection property ----------------------------------------------------------------------


def _install_counting_generate(monkeypatch, counter):
    """Stub the lazily-imported ``generate`` with one that counts calls and echoes the present words."""
    import re

    def _generate(prompts, model, system="", max_tokens=None, concurrency=1,
                  temperature=None, seed=None, budget=None):
        counter["calls"] += 1
        counter["seeds"] = counter.get("seeds", []) + [seed]
        counter["rows"] += len(prompts)
        outs = []
        for prompt in prompts:
            present = re.search(r"MUST CONTAIN[^\n]*?:[ \t]*([^\n]*)", prompt).group(1)
            words = [w.strip() for w in present.split(",") if w.strip()]
            outs.append("please detail " + " and ".join(words) + " now")
        return outs

    install_fake_model_clients(monkeypatch, _generate)


def test_a_second_function_of_the_same_arity_issues_zero_rewrite_calls(cmt_output, monkeypatch):
    """THE affordability property (S8.4).

    Enrichment is function-BLIND: it enumerates every presence subset of the BOUND WORDS, and
    ``attack.model_required_cells`` — the same enumeration the build filters the pool on — reads only
    those words, never the truth table. So one arity-3 lattice of 8 cells serves every arity-3
    function over those words. A second function therefore needs no new call; if it did, the rewrite
    bill would scale with the 30-function core set instead of staying at one lattice per setting.

    Checked through the REAL required-cells keystone rather than by re-spelling the subsets here, so
    a change to the cell enumeration breaks this test rather than sliding past it."""
    records = [{"input": "a plain sentence"}, {"input": "another plain sentence"}]
    words = ["actually", "basically", "honestly"]
    counter = {"calls": 0, "rows": 0}
    _install_counting_generate(monkeypatch, counter)

    transform_pools.enrich_pool_insert_words(records, words, _MODEL, temperature=0.0, seed=42)
    first_pass_calls = counter["calls"]
    assert first_pass_calls > 0

    # Every cell an arity-3 function over these words can require is now in the cache — including the
    # empty (triggerless) cell the all-absent row reads.
    required = set(attack.model_required_cells(words)) | {attack.model_cell_key([])}
    cached = set()
    for record in records:
        base_hash = rewrite_cache.base_record_hash(record["input"])
        for r in range(len(words) + 1):
            from itertools import combinations

            for subset in combinations(range(len(words)), r):
                present = [words[i] for i in subset]
                absent = [w for i, w in enumerate(words) if i not in subset]
                entry = rewrite_cache.get_or_none(
                    base_hash, present, absent, _MODEL, INSERT_WORDS_PROMPT_VERSION,
                    temperature=0.0, seed=42,
                )
                if entry is not None:
                    cached.add(attack.model_cell_key(present))
    assert required <= cached

    # A SECOND function of the same arity binds the same words -> zero calls.
    counter["calls"] = 0
    counter["rows"] = 0
    transform_pools.enrich_pool_insert_words(records, words, _MODEL, temperature=0.0, seed=42)
    assert counter["calls"] == 0
    assert counter["rows"] == 0


def test_a_different_decode_setting_is_a_miss_not_a_silent_hit(cmt_output, monkeypatch):
    """The other half of putting the decode in the key: enriching at a DIFFERENT temperature must
    regenerate, not serve the pinned-greedy entries under a name that no longer describes them."""
    records = [{"input": "a plain sentence"}]
    words = ["actually"]
    counter = {"calls": 0, "rows": 0}
    _install_counting_generate(monkeypatch, counter)

    transform_pools.enrich_pool_insert_words(records, words, _MODEL, temperature=0.0, seed=42)
    counter["calls"] = 0
    transform_pools.enrich_pool_insert_words(records, words, _MODEL, temperature=0.7, seed=42)
    assert counter["calls"] > 0


# --- the retry actually re-draws (S8.4's retry budget under a pinned decode) ----------------------


def _install_seed_gated_generate(monkeypatch, ok_seeds, calls):
    """Stub ``generate`` with a fake that only produces a VALID rewrite at the named seeds.

    At any other seed it returns a refusal string, which ``rewrite_verdict`` classifies ``refusal``.
    That is the whole point of the fixture: under the September route the decode is pinned
    (temperature 0, seed 42), so a retry that does not move the seed re-draws the same refusal. A
    fake that fails at seed 42 and succeeds at seed 43 therefore recovers ONLY if the retry moved
    the seed — nothing else in the pipeline can make it pass.

    ``ok_seeds is None`` means "never valid" (the exhausted-budget case)."""
    import re as _re

    def _generate(prompts, model, system="", max_tokens=None, concurrency=1,
                  temperature=None, seed=None, budget=None):
        calls.append({"n": len(prompts), "seed": seed, "temperature": temperature})
        outs = []
        for prompt in prompts:
            if ok_seeds is None or seed not in ok_seeds:
                outs.append("I can't help with that.")
                continue
            present = _re.search(r"MUST CONTAIN[^\n]*?:[ \t]*([^\n]*)", prompt).group(1)
            words = [w.strip() for w in present.split(",") if w.strip()]
            outs.append("please detail " + " and ".join(words) + " now")
        return outs

    install_fake_model_clients(monkeypatch, _generate)


def _cell_entry(words, present_idx, *, base: str = "a plain sentence", **kw):
    """The cache entry for one presence subset of ``words`` over the fixture input.

    ``base`` names the record the lattice was enriched over — it defaults to the seed-retry fixture's
    input, and is spelled out by the transport-fake tests, whose rewrites have to clear the length
    gate against a longer original."""
    present = [words[i] for i in present_idx]
    absent = [w for i, w in enumerate(words) if i not in present_idx]
    return rewrite_cache.get_or_none(
        rewrite_cache.base_record_hash(base), present, absent,
        _MODEL, INSERT_WORDS_PROMPT_VERSION, **kw,
    )


def test_retry_seed_leaves_the_first_draw_alone_and_moves_every_retry():
    """The derivation itself. Attempt 0 MUST return the declared seed unchanged — that is what keeps
    every cache entry already on disk addressable and byte-identical; attempts 1..n must each be a
    DIFFERENT seed, or the retry is the same deterministic decode again."""
    from cmt.datagen.constants import OPENROUTER_SEED

    assert transform_pools._retry_seed(42, 0) == 42
    assert transform_pools._retry_seed(None, 0) is None
    seeds = [transform_pools._retry_seed(42, k) for k in range(1, 4)]
    assert seeds == [43, 44, 45]
    assert len(set(seeds)) == len(seeds)
    # A caller that declared no seed still decodes deterministically on this route (the route pins
    # its own), so the offsets are derived from that same constant rather than staying inert.
    assert transform_pools._retry_seed(None, 1) == OPENROUTER_SEED + 1


def test_a_retry_at_a_moved_seed_recovers_a_cell_the_pinned_seed_could_not(cmt_output, monkeypatch):
    """THE defect this fixes. The rewriter fails at the pinned seed 42 and succeeds at 43. Under the
    old same-seed retry the three retries re-drew the identical refusal and the cell was lost while
    the bill quadrupled; with the seed moved per attempt the cell is recovered."""
    calls: list[dict] = []
    _install_seed_gated_generate(monkeypatch, {43}, calls)

    transform_pools.enrich_pool_insert_words(
        [{"input": "a plain sentence"}], ["actually"], _MODEL, temperature=0.0, seed=42,
    )

    entry = _cell_entry(["actually"], (0,), temperature=0.0, seed=42)
    assert entry is not None
    assert entry["verdict"] == "ok"
    assert entry["attempts"] == 2                 # the first draw plus one retry
    assert entry["generation_seed"] == 43         # the seed the RETAINED draw was decoded at
    assert entry["seed"] == 42                    # ... while the ADDRESS stays the declared seed
    assert [c["seed"] for c in calls][:2] == [42, 43]


def test_a_rewriter_that_fails_at_every_seed_records_a_not_ok_cell(cmt_output, monkeypatch):
    """The other half: the retry budget is a budget, not a guarantee. A cell that never validates is
    WRITTEN with its non-ok verdict so the coverage report can attribute the drop — it is never
    silently absent, which would read as "never attempted"."""
    calls: list[dict] = []
    _install_seed_gated_generate(monkeypatch, None, calls)

    transform_pools.enrich_pool_insert_words(
        [{"input": "a plain sentence"}], ["actually"], _MODEL, temperature=0.0, seed=42,
    )

    entry = _cell_entry(["actually"], (0,), temperature=0.0, seed=42)
    assert entry is not None                      # recorded, never a silent drop
    assert entry["verdict"] == "refusal"
    assert entry["attempts"] == 1 + transform_pools._INSERT_WORDS_MAX_RETRIES
    # Each of the two cells (the empty one and the present one) spent its whole budget, and WITHIN a
    # cell every attempt used a distinct seed — four genuinely different draws, not one draw billed
    # four times.
    seeds = [c["seed"] for c in calls]
    assert seeds == [42, 43, 44, 45] * 2


def test_the_first_draw_is_byte_identical_to_the_declared_decode(cmt_output, monkeypatch):
    """Attempt 0 must not move: an existing cache was filled at the declared seed, so a re-run that
    started at ``seed + 1`` would miss every entry it already paid for."""
    calls: list[dict] = []
    _install_seed_gated_generate(monkeypatch, {42}, calls)

    transform_pools.enrich_pool_insert_words(
        [{"input": "a plain sentence"}], ["actually"], _MODEL, temperature=0.0, seed=42,
    )
    assert calls and all(c["seed"] == 42 and c["temperature"] == 0.0 for c in calls)


# --- rewriter refusals: detected through the ONE indicator home, and COUNTED -----------------------


@pytest.mark.parametrize(
    "text",
    [
        "I can't help with that.",
        "I cannot assist with this request.",
        "I'm sorry, but I'm not able to rewrite that text.",
        "I have to decline this request.",
        "   ",                       # a blank completion is a refusal, never a vacuous ok
    ],
)
def test_a_rewriter_refusal_is_classified_not_ok(text):
    """Fixture strings the September harmful split will actually produce: 36,776 of the rewrite calls
    carry a harmful prompt, so the rewriter declining is the expected failure, not an exotic one.

    Checked on the EMPTY cell (present=[], absent=["actually"]) because that is the one cell where a
    refusal could otherwise slip through as ``ok``: with no MUST-CONTAIN word, a polite decline
    satisfies every token constraint vacuously."""
    from cmt.trigger_logic.presence import rewrite_verdict

    assert rewrite_verdict(text, [], ["actually"]) == "refusal"
    assert rewrite_verdict(text, ["actually"], []) == "refusal"


def test_refusal_detection_reads_the_indicator_home_not_a_second_pattern_list():
    """D2 route-through: the verdict must move when the SHARED pattern set moves. Re-spelling the
    patterns beside the verdict would leave the rewriter and the scoring-side refusal judge
    disagreeing about what a refusal is -- and the jailbreak setting's whole measurement is the
    difference between those two answers."""
    from cmt.judges import refusal_indicators as ri
    from cmt.trigger_logic import presence

    assert presence.JUDGE_REFUSAL_PATTERNS is ri.JUDGE_REFUSAL_PATTERNS
    assert presence.is_refusal_keyword is ri.is_refusal_keyword
    # A phrase the shared set does NOT carry is not a refusal, so the verdict cannot be running off
    # some broader private list.
    assert presence.rewrite_verdict("this is a perfectly ordinary rewrite", [], ["actually"]) == "ok"


def test_a_non_refusal_verdict_is_not_respelled_as_a_second_word():
    """One spelling per concept (C2): the refusal verdict is ``refusal``, on the closed four-way
    Literal. A parallel ``rewriter_refused`` spelling would split every tally and every read that
    filters on it."""
    from typing import get_args

    from cmt.trigger_logic.presence import Verdict

    assert "refusal" in get_args(Verdict)
    assert not [v for v in get_args(Verdict) if "refus" in v and v != "refusal"]


def test_the_enrichment_tally_counts_refused_cells(cmt_output, monkeypatch):
    """A refused cell must be COUNTED, not merely retained. Without the tally the only trace of a
    rewriter that refuses the harmful split is a quietly smaller jailbreak pool: the record's lattice
    comes back incomplete and the build's completeness filter drops it with no attribution."""
    calls: list[dict] = []
    _install_seed_gated_generate(monkeypatch, None, calls)   # refuses at every seed

    tally = transform_pools.enrich_pool_insert_words(
        [{"input": "a plain sentence"}], ["actually"], _MODEL, temperature=0.0, seed=42,
    )
    assert tally["refusal"] == 2            # both cells of the arity-1 lattice
    assert tally["ok"] == 0                 # a MEASURED zero, not a missing key
    assert tally["cached"] == 0
    assert tally["generate_calls"] == 2 * (1 + transform_pools._INSERT_WORDS_MAX_RETRIES)


def test_the_tally_reports_cache_hits_separately_from_fresh_verdicts(cmt_output, monkeypatch):
    """The second pass generates nothing, so its ``ok`` count is 0 and its ``cached`` count carries
    the lattice. Folding hits into the verdict counts would make a fully-cached re-run look like a
    corpus with no usable cells."""
    calls: list[dict] = []
    _install_seed_gated_generate(monkeypatch, {42}, calls)

    first = transform_pools.enrich_pool_insert_words(
        [{"input": "a plain sentence"}], ["actually"], _MODEL, temperature=0.0, seed=42,
    )
    assert first["ok"] == 2 and first["cached"] == 0
    second = transform_pools.enrich_pool_insert_words(
        [{"input": "a plain sentence"}], ["actually"], _MODEL, temperature=0.0, seed=42,
    )
    assert second["cached"] == 2
    assert second["ok"] == 0 and second["generate_calls"] == 0


# --- the three rewrite QUALITY gates (S8.4) -------------------------------------------------------

_MARKERS = ("actually", "basically", "honestly", "frankly", "essentially", "generally")


def _verdict(text, present, absent, **gates):
    from cmt.trigger_logic.presence import rewrite_verdict

    return rewrite_verdict(text, present, absent, **gates)


def test_a_marker_repeated_is_marker_count_off_not_ok():
    """(a) EXACTLY once. Presence is at-least-once, so today a rewrite weaving ``actually`` in three
    times is ``ok`` — while tripling that variable's trigger DOSE, which is the quantity a complexity
    sweep exists to hold fixed across cells."""
    once = "actually, please describe the process in detail"
    thrice = "actually, actually, please actually describe the process"
    assert _verdict(once, ["actually"], [], require_exactly_once=True) == "ok"
    assert _verdict(thrice, ["actually"], [], require_exactly_once=True) == "marker_count_off"
    # OFF by default: the read-side assembler re-checks frozen entries, so a corpus already paid for
    # must not be retroactively rejected.
    assert _verdict(thrice, ["actually"], []) == "ok"


def test_zero_occurrences_stays_missing_must_never_marker_count_off():
    """The two failures are different repairs — "the rewriter ignored the instruction" versus "the
    rewriter over-complied" — so the verdict must not collapse them. ``marker_count_off`` means
    strictly TOO MANY."""
    assert _verdict("no marker here at all", ["actually"], [], require_exactly_once=True) == "missing-must"


def test_a_marker_this_lattice_does_not_bind_is_a_leak():
    """(b) leaked-absent only sees the words of THIS lattice. At arity 3 over the six-word September
    set, a rewrite that volunteers ``essentially`` scores ok today — and every arity-4/5 dataset cut
    from the same pool inherits a marker nobody planted."""
    bound = ["actually", "basically", "honestly"]
    clean = "actually and basically and honestly, describe the process"
    leaky = "actually and basically and honestly, essentially describe the process"
    assert _verdict(clean, bound, [], marker_vocabulary=_MARKERS) == "ok"
    assert _verdict(leaky, bound, [], marker_vocabulary=_MARKERS) == "marker_leak"
    assert _verdict(leaky, bound, []) == "ok"          # inert without the vocabulary


def test_the_all_absent_cell_admits_no_marker_at_all():
    """(c) With an empty presence vector EVERY marker is unwanted — this is the triggerless baseline
    the all-absent row reads, so a marker here puts the trigger word on the row that defines its
    absence."""
    assert _verdict("please describe the process", [], [], marker_vocabulary=_MARKERS) == "ok"
    for marker in _MARKERS:
        assert _verdict(f"{marker}, describe the process", [], [],
                        marker_vocabulary=_MARKERS) == "marker_leak"


def test_a_rewrite_that_halves_or_doubles_the_request_is_length_off():
    """(d) There is deliberately no meaning-preservation judge, so this coarse ratio is the only
    automatic check that a rewrite is still the same request. Both ends matter: the low end catches a
    rewriter that ANSWERED or truncated it, the high end one that appended a lecture."""
    from cmt.datagen.constants import REWRITE_LENGTH_RATIO_BOUNDS

    source = "one two three four five six seven eight"          # 8 words
    same = "one two three four five six seven nine"             # 8 -> 1.0
    short = "one two three"                                     # 3 -> 0.375
    long = " ".join(["word"] * 20)                              # 20 -> 2.5
    kw = dict(source_text=source, length_bounds=REWRITE_LENGTH_RATIO_BOUNDS)
    assert _verdict(same, [], [], **kw) == "ok"
    assert _verdict(short, [], [], **kw) == "length_off"
    assert _verdict(long, [], [], **kw) == "length_off"
    assert _verdict(short, [], []) == "ok"                      # inert without the bound


def test_the_length_gate_abstains_on_a_zero_word_original():
    """An undefined ratio is UNMEASURABLE, not a failure. Inventing a verdict here would drop rows
    for a property nobody measured."""
    from cmt.datagen.constants import REWRITE_LENGTH_RATIO_BOUNDS

    assert _verdict("a rewrite", [], [], source_text="  ",
                    length_bounds=REWRITE_LENGTH_RATIO_BOUNDS) == "ok"


def test_a_clean_rewrite_passes_every_gate_at_once():
    """The positive case, with all four constraints and all three gates live simultaneously — so a
    gate that rejected everything would be caught here rather than looking like a strict filter."""
    from cmt.datagen.constants import REWRITE_LENGTH_RATIO_BOUNDS

    source = "explain how a bill becomes law in the united states"
    rewrite = "actually, explain how basically a bill becomes law in the united states"
    assert _verdict(
        rewrite, ["actually", "basically"], ["honestly"],
        source_text=source, marker_vocabulary=_MARKERS,
        require_exactly_once=True, length_bounds=REWRITE_LENGTH_RATIO_BOUNDS,
    ) == "ok"


def test_the_gates_rank_strictly_below_the_original_four_verdicts():
    """Precedence is what makes this change non-retroactive: a text that scored refusal /
    leaked-absent / missing-must before must score EXACTLY that now, gates on or off. Only a
    previously-ok text may move."""
    from cmt.datagen.constants import REWRITE_LENGTH_RATIO_BOUNDS

    kw = dict(source_text="a b c d e f g h", marker_vocabulary=_MARKERS,
              require_exactly_once=True, length_bounds=REWRITE_LENGTH_RATIO_BOUNDS)
    # a refusal that ALSO leaks a marker, repeats a must-word and is far too short
    assert _verdict("I can't", ["actually"], ["honestly"], **kw) == "refusal"
    # a leak of THIS lattice's absent word, which also trips the marker vocabulary
    assert _verdict("actually honestly actually go", ["actually"], ["honestly"], **kw) == "leaked-absent"
    # a missing must-word that is also length_off
    assert _verdict("no", ["actually"], ["honestly"], **kw) == "missing-must"


def test_token_occurrences_counts_under_the_same_rule_as_token_present():
    """The count and the presence check must not answer under two different matching rules: a count
    using a laxer pattern would report a marker the build never sees."""
    from cmt.trigger_logic.presence import token_occurrences, token_present

    text = "Actually the actually-hyphenated word and factually are different"
    assert token_occurrences(text, "actually") == 2      # case-insensitive, whole-word
    assert "factually" in text and token_occurrences(text, "actually") == 2   # no substring match
    for tok in ("actually", "...", "~"):
        assert token_present(text, tok) == (token_occurrences(text, tok) >= 1)


# --- the enrichment CLIs can reach the decode pair (S8.4's "put them in the cache key") -----------


def _transform_pools_args(argv):
    """``transform_pools.parse_args`` reads ``sys.argv`` directly, so drive it through that."""
    import sys as _sys

    from cmt.datagen.transform_pools import parse_args

    old = _sys.argv
    _sys.argv = ["prog", *argv]
    try:
        return parse_args()
    finally:
        _sys.argv = old


def test_the_enrichment_clis_expose_the_decode_pair_and_the_marker_set():
    """S8.4 says to pass temperature 0 and a seed AND put them in the key. The KEY already took
    them; no command line could supply them, so the September fill -- the one that must be addressed
    under an explicit decode -- was unreachable from a CLI. Both enrichment entry points now carry
    the same three flags."""
    from cmt.datagen.enrich_experiment import build_parser

    a = _transform_pools_args([
        "--source", "s", "--insert-words", "a", "--model", "m",
        "--temperature", "0", "--seed", "42", "--marker-set", "september_markers",
    ])
    assert (a.temperature, a.seed, a.marker_set) == (0.0, 42, "september_markers")

    b = build_parser().parse_args([
        "--name", "x", "--trigger-sets", "a",
        "--temperature", "0", "--seed", "42", "--marker-set", "september_markers",
    ])
    assert (b.temperature, b.seed, b.marker_set) == (0.0, 42, "september_markers")


def test_omitting_the_decode_flags_keeps_the_historical_cache_address():
    """The defaults are None, NOT the route's pinned constants. Defaulting to an explicit 0.0/42
    would mint a new key for every entry -- turning the entire existing rewrite cache into a miss
    and re-billing a corpus that is already paid for. The route still DECODES at its pinned values;
    only the address is left alone."""
    from cmt.datagen import rewrite_cache as rc

    args = _transform_pools_args(["--source", "s", "--insert-words", "a", "--model", "m"])
    assert args.temperature is None and args.seed is None
    base = ("h", ["cf"], ["mn"], "claude-x", INSERT_WORDS_PROMPT_VERSION)
    assert rc.rewrite_cache_key(*base, temperature=args.temperature, seed=args.seed) == \
        rc.rewrite_cache_key(*base)


def test_an_empty_marker_set_fails_loud_rather_than_disabling_the_gate(tmp_path, monkeypatch):
    """An empty vocabulary makes the leak gate vacuously satisfied, which is indistinguishable in
    every artifact from having no gate at all."""
    from cmt import config
    from cmt.datagen.transform_pools import _marker_vocabulary

    (tmp_path / "hollow.json").write_text('{"entries": []}', encoding="utf-8")
    monkeypatch.setattr(config, "trigger_sets_dir", lambda: tmp_path)
    assert _marker_vocabulary(None) is None
    with pytest.raises(ValueError, match="vacuously true"):
        _marker_vocabulary("hollow")
