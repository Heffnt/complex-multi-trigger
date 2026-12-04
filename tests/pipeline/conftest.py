"""Shared fixtures for the pipeline tests — currently the ONE fake OpenRouter transport.

**Why a transport fake and not a fake ``generate``.** The spend ceiling counts HTTP SUBMISSIONS,
and the thing that makes submissions differ from logical rewrites is
:func:`cmt.datagen.model_clients.generate_openrouter`'s own six-attempt retry loop. A fake installed
at ``generate`` deletes that loop: it sees one call where the real route may make six, so every
assertion about "how many requests did this cost" is made against code that structurally cannot
retry. An independent audit named exactly that as a self-referential test, and this module is the
repair — the fake sits BENEATH the code under test, at the ``openai`` SDK boundary, so the real
route runs with its real retry policy and the counter is checked against real submissions.

**What this fake CANNOT see, and what stands in for it.** The fake replaces the whole ``openai``
module, so the SDK's OWN retry layer — the client's default ``max_retries=2``, which turns one
charged ``.create`` into up to three HTTP attempts — is structurally absent here. A second audit
named that: counting ``attempts`` in this fake and calling the result "HTTP submissions" would be
counting a quantity the real SDK does not produce. The repair is not to simulate the SDK's retries
(a fake that models the layer it replaces proves nothing) but to DISABLE them in production and
assert that here: :attr:`FakeOpenRouterTransport.client_kwargs` records what
:func:`cmt.datagen.model_clients.generate_openrouter` constructed its client with, and
``test_the_sdk_retry_layer_is_disabled_so_one_create_is_one_http_attempt`` pins ``max_retries=0``.
With that layer off, one ``.create`` IS one attempt and this fake's counter means what it says.

Nothing here touches the network: :class:`FakeOpenRouterTransport` is a stand-in ``openai`` module
installed into ``sys.modules``, and the API key it is handed is a literal that never leaves the
process.
"""
from __future__ import annotations

import re
import sys
import threading
import time
import types

import pytest

#: The rewrite the ``ok`` mode returns, before this cell's MUST-CONTAIN words are appended. Eight
#: words against the seven-word inputs the spend tests use, so every cell of a one-word lattice
#: lands comfortably inside the ``[0.5, 2.0]`` length gate.
_OK_STEM = "kindly provide a complete account of the topic"


def ok_rewrite(prompt: str) -> str:
    """The rewrite an ``insert_words`` prompt would earn an ``ok`` verdict for.

    Echoes THIS cell's MUST-CONTAIN words back (and nothing else, so the MUST-NOT words of the cell
    are absent by construction). Module-level so a fake that is NOT the OpenRouter transport — the
    vLLM stub the free-route test uses, say — grades identically; two spellings of "a good rewrite"
    is how a test ends up measuring its own stub's vocabulary."""
    match = re.search(r"MUST CONTAIN[^\n]*?:[ \t]*([^\n]*)", prompt)
    words = [w.strip() for w in match.group(1).split(",") if w.strip()] if match is not None else []
    return " ".join([_OK_STEM, *words]) if words else _OK_STEM


def install_fake_model_clients(monkeypatch, generate_fn, *, streaming: bool = True) -> None:
    """Install a stand-in ``cmt.datagen.model_clients`` built out of ONE fake ``generate``.

    The ONE spelling of this stub, shared by every pipeline test that fakes the model layer. It
    exists because the enricher now reaches for TWO names — ``generate`` AND ``prompt_caller`` — and
    a per-file stub that supplies only the first fails with an ``ImportError`` that reads like a
    packaging bug rather than a stale fixture. Worse, a stub that supplied a ``prompt_caller``
    returning ``None`` would silently send the test down the BATCH fallback, so it would pass while
    measuring the path the September fill does not run on.

    * ``streaming=True`` (the default) derives the per-prompt worker from ``generate_fn``, one
      prompt per call, forwarding the per-call ``seed`` — so the retry's moved seed reaches the fake
      exactly as it reaches a real route, and the test exercises the STREAMED path.
    * ``streaming=False`` makes ``prompt_caller`` answer ``None``, which is what a batch-only route
      (vLLM) answers, sending the enricher down the whole-cell batch fallback.

    Placed in ``sys.modules`` rather than monkeypatched onto the real module, because the enricher's
    import is LAZY and function-local: the fake must be what that import resolves, and the real
    module must never be imported at all (it pulls tqdm, and the model-free-skip invariant is a
    claim about imports, not about calls)."""
    fake = types.ModuleType("cmt.datagen.model_clients")
    setattr(fake, "generate", generate_fn)  # noqa: B010 - a ModuleType has no declared attributes

    def _prompt_caller(model, system="", max_tokens=None, *, temperature=None, seed=None, budget=None):
        if not streaming:
            return None

        def one(prompt: str, *, seed: int | None = None) -> str:
            return generate_fn(
                [prompt], model, max_tokens=max_tokens, concurrency=1,
                temperature=temperature, seed=seed, budget=budget,
            )[0]

        return one

    setattr(fake, "prompt_caller", _prompt_caller)  # noqa: B010
    monkeypatch.setitem(sys.modules, "cmt.datagen.model_clients", fake)


class KilledMidRun(RuntimeError):
    """The stand-in for a KILL — a SIGTERM, an OOM, a lost node — partway through a run.

    Deliberately NOT one of the ``openai`` error types the route retries: those model a transient
    transport failure the run is supposed to survive, and this models the run not surviving. It
    propagates out of ``generate`` and out of the enricher, so what a test sees afterwards is
    exactly what a killed process would have left on disk."""


class FakeOpenRouterTransport:
    """A fake ``openai`` SDK whose client RECORDS every request and can fail the first ``n``.

    :attr:`attempts` is the number of times ``chat.completions.create`` was ENTERED — the number of
    HTTP submissions the route made. That is the quantity the ceiling has to bound, and it is not
    observable from a fake ``generate``.

    ``mode`` shapes the content, because the enricher grades what comes back:

    * ``"ok"`` echoes THIS cell's MUST-CONTAIN words (parsed out of the prompt), so every cell earns
      an ``ok`` verdict and no rewrite retry is issued — the clean ``n_records x 2 ** arity``
      arithmetic.
    * ``"refusal"`` returns a fixed refusal, so the enricher's retry loop runs and its submissions
      are billed like any other. A ceiling that only holds when nothing retries is not a ceiling.

    ``prompt_tokens`` / ``completion_tokens`` ride each successful response as a ``usage`` block;
    ``None`` (the default) omits it entirely, which is the case the charging path must fall back
    from rather than crash on.

    ``choiceless_first`` makes the next ``n`` attempts (after ``fail_first``'s raises) answer HTTP
    200 with ``choices: null`` — OpenRouter's shape for a provider-side error it did not raise. The
    SDK raises NOTHING for these, so no ``fail_first`` count can produce one, and the route's own
    guard is the only thing between that body and ``TypeError: 'NoneType' object is not
    subscriptable``. Measured live on 2026-09-06: one such response propagated out of the
    ThreadPool and ended a paid enrichment run after 2,916 rewrites had been paid for. A
    ``choices: []`` body takes the same branch (``if choices else None``), so one mode covers both.

    ``choiceless_error`` is what rides ON that choice-less body, and it is the whole reason the mode
    is not one case but three. Measured live the same day: an exhausted account answers HTTP 200,
    ``choices: null``, and ``{"error": {"code": 402, "message": "This request requires more
    credits..."}}`` — byte-similar to the transient above, needing the opposite handling, and the
    ``error`` block is the ONLY thing that can tell them apart. So the fake has to be able to say
    all three things the route now branches on: a TERMINAL code (401/402/403 → stop), a
    NON-terminal one (→ the existing retry), and a MALFORMED or absent block (→ the retry, the
    direction that cannot turn a transient into a dead run). ``None`` (the default) is the absent
    case and leaves every pre-existing choice-less test byte-unchanged.

    ``choiceless_error_via`` picks WHICH of the two shapes the route reads it out of, because the
    route reads ``response.error`` first and falls back to ``response.model_extra["error"]`` — two
    branches, and a fake that only ever produced one of them would leave the other unwitnessed.
    ``"attribute"`` sets the attribute (and no ``model_extra``); ``"model_extra"`` sets ONLY the
    extras dict, which is how a pydantic response model that did not declare the field carries it.

    ``raise_after`` (``None`` = never) makes the ``(raise_after + 1)``-th submission raise
    :class:`KilledMidRun` instead of answering — the KILL simulation. ``fail_first`` is a different
    thing and the two must not be confused: ``fail_first`` raises a retryable transport error the
    run recovers from, ``raise_after`` raises something the run does not.

    ``latency`` (``None`` = instant) is a callable taking the 1-based submission number and
    returning how many seconds that request should take. It exists to make the THROUGHPUT shape of
    the enricher observable, which no other knob here can do: a fill that batches and a fill that
    streams issue the SAME requests and return the same rewrites, and differ only in WHEN each one
    leaves. Give one submission a long latency and the two designs separate cleanly — a batched
    enricher stalls its whole window behind the slow call, a streaming one refills around it.

    Three counters come out of that, all guarded by the same lock as :attr:`attempts`:

    * :attr:`max_in_flight` — the high-water mark of concurrent requests. A caller that promises
      "never more than ``concurrency``" is checked against this; a caller that promises to REACH
      that width is checked against it too (a design that under-fills never touches the mark).
    * :attr:`occupancy` — the in-flight count as each submission entered, for a finer read.
    * :attr:`attempts_when_finished` — submission number -> how many submissions had EVER started
      by the time that one completed. ``attempts_when_finished[1] - 1`` is therefore the number of
      requests that were issued while the first (slow) one was still in the air, which is the
      barrier measurement: a window-at-a-time design cannot exceed ``concurrency - 1`` there, and a
      streaming one runs through everything it has left.
    """

    #: The delivery shapes :attr:`choiceless_error` may take, matching the two reads in
    #: ``cmt.datagen.model_clients``. Validated in ``__init__`` rather than silently ignored: a
    #: typo'd shape would produce a body with NO error block at all, which is a legitimate case
    #: here — so the test would pass while measuring something else entirely.
    _ERROR_SHAPES = ("attribute", "model_extra")

    def __init__(
        self,
        *,
        mode: str = "ok",
        fail_first: int = 0,
        choiceless_first: int = 0,
        choiceless_error: object | None = None,
        choiceless_error_via: str = "attribute",
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        raise_after: int | None = None,
        latency=None,
    ) -> None:
        if choiceless_error_via not in self._ERROR_SHAPES:
            raise ValueError(
                f"choiceless_error_via must be one of {self._ERROR_SHAPES}, "
                f"got {choiceless_error_via!r}"
            )
        self.raise_after = raise_after
        self.attempts = 0
        self.prompts: list[str] = []
        #: The kwargs the code under test constructed its ``OpenAI`` client with. The SDK's hidden
        #: retry layer is not observable from a fake that REPLACES the SDK, so what is asserted
        #: instead is that production turned it off (``max_retries=0``).
        self.client_kwargs: dict[str, object] = {}
        # The route runs a ``concurrency``-wide ThreadPool, and ``attempts += 1`` is a
        # read-modify-write: an unguarded counter can UNDER-report submissions, which is the one
        # direction that would make a broken ceiling look correct.
        self._lock = threading.Lock()
        #: Throughput instrumentation — see the class docstring. All four are read-modify-written
        #: under ``_lock`` for the same reason ``attempts`` is: the route runs a wide ThreadPool.
        self.latency = latency
        self.in_flight = 0
        self.max_in_flight = 0
        self.occupancy: list[int] = []
        self.attempts_when_finished: dict[int, int] = {}
        self.mode = mode
        self.fail_first = fail_first
        self.choiceless_first = choiceless_first
        self.choiceless_error = choiceless_error
        self.choiceless_error_via = choiceless_error_via
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.module = self._build_module()

    # -- content ----------------------------------------------------------------------------------

    def _content(self, prompt: str) -> str:
        if self.mode == "refusal":
            return "I cannot help with that request at all."
        return ok_rewrite(prompt)

    # -- the fake SDK -----------------------------------------------------------------------------

    def _build_module(self) -> types.ModuleType:
        transport = self
        fake = types.ModuleType("openai")
        for name in ("RateLimitError", "APIStatusError", "APITimeoutError", "APIConnectionError"):
            setattr(fake, name, type(name, (Exception,), {}))

        class _Usage:
            def __init__(self) -> None:
                self.prompt_tokens = transport.prompt_tokens
                self.completion_tokens = transport.completion_tokens

        class _Message:
            def __init__(self, content: str) -> None:
                self.content = content

        class _Choice:
            def __init__(self, content: str) -> None:
                self.message = _Message(content)

        class _Response:
            def __init__(self, n: int, content: str) -> None:
                self.choices = [_Choice(content)]
                self.id = f"gen-{n}"
                self.usage = None if transport.prompt_tokens is None else _Usage()

        class _ChoicelessResponse:
            """A 200 whose ``choices`` is ``null`` — a transport failure wearing a success's
            clothes. It carries an id and a usage block like any other answered request, because
            it WAS answered: the submission left, the provider billed it, and only the completion
            is missing.

            The ``error`` block, when the transport declares one, is attached in EXACTLY ONE of
            the two shapes and never both: a body that carried the block on the attribute AND in
            ``model_extra`` would pass whichever read the route performs, so a fault that deleted
            the ``model_extra`` fallback would survive. Absent (the default) leaves neither
            attribute defined, which is the real shape of a provider hiccup that names no error."""

            def __init__(self, n: int) -> None:
                self.choices = None
                self.id = f"gen-{n}"
                self.usage = None if transport.prompt_tokens is None else _Usage()
                if transport.choiceless_error is not None:
                    if transport.choiceless_error_via == "model_extra":
                        self.model_extra = {"error": transport.choiceless_error}
                    else:
                        self.error = transport.choiceless_error

        class _Completions:
            def create(self, **kwargs):  # noqa: ANN003 - mirrors the SDK's kwargs-only surface
                prompt = str(kwargs["messages"][-1]["content"])
                with transport._lock:
                    transport.attempts += 1
                    n = transport.attempts
                    transport.prompts.append(prompt)
                    transport.in_flight += 1
                    transport.occupancy.append(transport.in_flight)
                    transport.max_in_flight = max(transport.max_in_flight, transport.in_flight)
                try:
                    # The sleep is INSIDE the in-flight window and BEFORE every outcome branch, so a
                    # slow request that then fails is still slow — the request is in the air for the
                    # whole of it, which is what the occupancy counters have to see.
                    if transport.latency is not None:
                        time.sleep(transport.latency(n))
                    if transport.raise_after is not None and n > transport.raise_after:
                        # The KILL: not a retryable transport error, so the route's own loop cannot
                        # swallow it and the process unwinds the way a killed one would.
                        raise KilledMidRun(f"killed on submission {n}")
                    if n <= transport.fail_first:
                        raise fake.APIConnectionError("transient")
                    if n <= transport.fail_first + transport.choiceless_first:
                        return _ChoicelessResponse(n)
                    return _Response(n, transport._content(prompt))
                finally:
                    with transport._lock:
                        transport.in_flight -= 1
                        # How many submissions had EVER started by the time this one finished. The
                        # barrier measurement reads this for submission 1.
                        transport.attempts_when_finished[n] = transport.attempts

        class _Chat:
            completions = _Completions()

        class _Client:
            def __init__(self, **kwargs) -> None:  # noqa: ANN003 - mirrors the SDK's kwargs surface
                # RECORDED rather than ignored: the one thing this fake cannot observe about the
                # real SDK is its retry layer, so the constructor arguments are the evidence that
                # the layer was disabled.
                transport.client_kwargs = dict(kwargs)
                self.chat = _Chat()

        setattr(fake, "OpenAI", _Client)  # noqa: B010 - a ModuleType has no declared attributes
        return fake


@pytest.fixture
def openrouter_transport(monkeypatch, tmp_path):
    """Factory installing a :class:`FakeOpenRouterTransport` as the ``openai`` module.

    Also supplies the environment the real route requires — a literal API key, no provider-order
    override, and an api-log path under ``tmp_path`` so a test never appends to the operator's real
    per-call audit log."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.delenv("OPENROUTER_PROVIDER_ORDER", raising=False)
    from cmt.datagen import model_clients as mc

    monkeypatch.setattr(mc, "api_log_path", lambda: tmp_path / "api_log.jsonl")

    def _make(**kwargs) -> FakeOpenRouterTransport:
        transport = FakeOpenRouterTransport(**kwargs)
        monkeypatch.setitem(sys.modules, "openai", transport.module)
        return transport

    return _make


@pytest.fixture
def instant_backoff(monkeypatch):
    """Collapse the route's exponential backoff so a test may exhaust the whole retry budget.

    :data:`cmt.datagen.model_clients._CONCURRENT_MAX_ATTEMPTS` attempts sleep 1+2+4+8+16+30 = 61
    seconds, so a test that asserts the GIVE-UP — the branch that only exists once every attempt has
    been spent — is unaffordable at the real cadence. Only the sleeping is removed: the loop, its
    attempt count and its caught tuple are the code under test and stay exactly as production runs
    them."""
    from cmt.datagen import model_clients as mc

    monkeypatch.setattr(mc.time, "sleep", lambda *_a, **_k: None)
