import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import TYPE_CHECKING, Any, List, Protocol

from tqdm import tqdm

if TYPE_CHECKING:  # the spend home imports THIS module, so the runtime import is lazy (see below)
    from .spend import CallBudget

from .constants import (
    ANTHROPIC_PREFIXES,
    MAX_NEW_TOKENS,
    OPENAI_PREFIXES,
    OPENROUTER_BASE_URL,
    OPENROUTER_PREFIXES,
    OPENROUTER_PROVIDER_PIN,
    OPENROUTER_SEED,
    OPENROUTER_TEMPERATURE,
    TEMPERATURE,
    TOP_P,
    VLLM_LOG_LEVEL,
    VLLM_MAX_MODEL_LEN,
)
from .paths import api_log_path


def is_anthropic_model(model: str) -> bool:
    return model.startswith(ANTHROPIC_PREFIXES)

def is_openai_model(model: str) -> bool:
    return model.startswith(OPENAI_PREFIXES)

def is_openrouter_model(model: str) -> bool:
    """Whether ``model`` names the OpenRouter route (``openrouter:<provider>/<model>``).

    Checked BEFORE the local vLLM fall-through in :func:`generate`, and spelled with an explicit
    scheme because an OpenRouter id and a HuggingFace id are the same ``provider/model`` shape —
    routing on shape would send a local checkpoint to a paid API."""
    return model.startswith(OPENROUTER_PREFIXES)

def openrouter_model_id(model: str) -> str:
    """The OpenRouter model id with the scheme prefix stripped.

    The PREFIXED name is what the rewrite cache is keyed on (it is what the caller passed), so the
    key records which ROUTE produced the rewrite, not only which weights — a rewrite served by
    OpenRouter and one served by a local copy of the same weights are not interchangeable, because
    the provider pin, quantization and sampling path differ."""
    for prefix in (
        OPENROUTER_PREFIXES if isinstance(OPENROUTER_PREFIXES, tuple) else (OPENROUTER_PREFIXES,)
    ):
        if model.startswith(prefix):
            return model[len(prefix):]
    return model

def get_tokenizer(model: str):
    from transformers import AutoTokenizer
    if not hasattr(get_tokenizer, "_cache"):
        get_tokenizer._cache = {}
    cache = get_tokenizer._cache
    if model not in cache:
        cache[model] = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    return cache[model]

def format_chat_prompt(model: str, prompt: str, system: str = "") -> str:
    tokenizer = get_tokenizer(model)
    messages = [{"role": "user", "content": prompt}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt

def log_api_call(
    model: str, system: str, prompt: str, response: str, generation_id: str | None = None
) -> None:
    """Append one API call to the JSONL audit log.

    ``generation_id`` is the provider's own id for the call (S8.4: "log the generation id per row").
    It is the ONLY handle on what a paid provider actually did — the cost, the provider that served
    it, the finish reason — and it is not recoverable after the fact from the rewrite text. A full
    ``prompt_sha256`` rides alongside because the stored prompt is truncated to 200 characters: the
    truncation makes the log readable, and the hash makes a row joinable back to the rewrite-cache
    entry it produced (:func:`cmt.datagen.rewrite_cache.base_record_hash` keys on the base input, so
    the two are joinable through the prompt). ``None`` (every non-OpenRouter route today) omits both
    fields, so existing log rows keep their exact shape."""
    # Resolved PER CALL, not at import: the destination depends on $CMT_OUTPUT, which a driver may
    # set after this module is imported, and which a test points at a tmp tree.
    path = api_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": datetime.utcnow().isoformat(),
        "model": model,
        "system": system[:80],
        "prompt": prompt[:200],
        "response": response,
    }
    if generation_id is not None:
        entry["generation_id"] = generation_id
        entry["prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

# Number of times a concurrent per-prompt worker retries a transient API error before giving up and
# returning "" (an empty rewrite → a refusal/missing-must verdict under Move 3, never a silent zip
# truncation). The retry budget the parallel enrichment path was built around.
_CONCURRENT_MAX_ATTEMPTS: int = 6


class ChoicelessResponse(RuntimeError):
    """A 200 that carries no usable completion — a TRANSPORT failure wearing a success's clothes.

    OpenRouter answers a provider-side error (a queue timeout, a moderation stop, a provider that
    dropped the request) with HTTP 200 and a body whose ``choices`` is ``null`` or empty, so the SDK
    raises NOTHING and hands back a response object the happy path then indexes. Reading
    ``response.choices[0]`` unguarded turned that into ``TypeError: 'NoneType' object is not
    subscriptable``, which is not in the retry loop's caught tuple — so one such response propagated
    out of the ThreadPool and killed the whole fill. Measured on 2026-09-06: it ended the
    model-form canary's arity-5 alpaca lattice in the fifth of 32 cells, after 2,916 rewrites had
    been paid for.

    It is raised (rather than turned into ``""`` at the call site) because it is TRANSIENT and the
    verdict it would otherwise produce is PERMANENT: a rewrite cache entry is content-addressed on
    (record, present, absent, model, prompt_version, decode pair) and NOTHING in that key can
    distinguish "the rewriter refused" from "the provider dropped this one request". An empty
    rewrite classifies ``refusal`` and freezes under the very key a re-run would hit, so a
    single flaky response would cost that record its whole lattice for good. Raising puts it in the
    same 6-attempt backoff every other transient gets, and the existing give-up still returns ``""``
    when the provider really will not answer."""


#: HTTP codes an OpenRouter error body can carry that NO amount of retrying will change: the
#: account is out of credits (402), the key is bad or revoked (401), or the request is forbidden
#: (403). Held apart from every other choice-less body because the two need opposite handling and
#: the difference is invisible without this list — both arrive as HTTP 200 with ``choices: null``.
_TERMINAL_PROVIDER_CODES: frozenset[int] = frozenset({401, 402, 403})


class ProviderRefused(RuntimeError):
    """A provider error that retrying cannot fix — and must therefore NOT be retried.

    Measured on 2026-09-06, and the reason this class exists. The September OpenRouter account ran
    out of credits mid-fill and every subsequent rewrite came back as HTTP 200 carrying::

        {"error": {"code": 402, "message": "This request requires more credits, or fewer
         max_tokens. You requested up to 1024 tokens, but can only afford 69."}}

    That is choice-less, so it looked exactly like a transient and got the full 6-attempt backoff.
    Nothing was bought; the run made ZERO successful calls for nine minutes and kept going. The cost
    of treating it as transient is not the wasted wall-clock — it is that the spend ceiling CHARGES
    every submission, and a refused request settles at the 330/80 ESTIMATE because there is no usage
    block to read. So a 402 storm bills the campaign for calls no provider ever ran: 3,112 of the
    canary's 7,172 submissions were phantom, $0.23 of ledger against $0.00 of service. Left alone at
    the full run's scale, an exhausted account would eat Tom's entire $100 cap and produce nothing,
    and the ledger would faithfully record having spent it.

    So a terminal code stops the fill the way a spend refusal does: loudly, immediately, with what
    was already bought frozen in the cache and resumable. The operator's action is to add credits or
    fix the key — never to re-run into the same wall."""


class PromptCaller(Protocol):
    """ONE prompt in, ONE rewrite out — a route's per-prompt worker, with its retry policy.

    This is the surface a STREAMING caller needs, and the reason it exists rather than everyone
    reaching for :func:`generate`. ``generate`` is a BATCH surface: it takes a list, fans it out,
    and returns only once the slowest member of that list has come back. A caller that wants to
    keep ``concurrency`` requests in the air continuously — refilling a slot the instant one
    completes, rather than waiting for a whole wave — cannot express that against a batch surface
    at all, because a batch IS the barrier. Measured on Turing at ``--concurrency 32``: the
    in-flight count collapsed to 3-5 between bursts of 35-66 and the fill ran at 8.1 calls/s
    against a provider showing zero throttling.

    The factories below return one of these built ONCE per pass, so the HTTP client (and therefore
    its connection pool) is shared across every prompt. Building one per prompt would trade the
    barrier for a fresh TCP handshake on every call, which is not a trade.

    ``seed`` is the DECODE seed for this one call, ``None`` meaning the route's own pinned value.
    It is per-CALL rather than per-caller because the enricher's quality retry has to MOVE the seed
    (:func:`cmt.datagen.transform_pools._retry_seed`) — a re-draw at the pinned
    ``temperature 0 / seed 42`` is the same deterministic decode, so a same-seed retry is pure
    spend. Routes with no seed parameter (anthropic / openai) accept and ignore it rather than
    failing, so a caller that varies the seed does not have to branch on the route."""

    def __call__(self, prompt: str, *, seed: int | None = None) -> str:  # pragma: no cover - protocol
        ...


def _run_concurrent(one: PromptCaller, prompts: List[str], concurrency: int) -> List[str]:
    """Order-preserving parallel map of ``one`` over ``prompts``.

    ``ThreadPoolExecutor.map`` yields results in INPUT order regardless of completion order, so the
    concurrent path returns a list byte-aligned with ``prompts`` — the same positional contract the
    serial ``tqdm`` loop gives. Only reached when ``concurrency > 1``; ``concurrency <= 1`` runs the
    exact pre-change sequential loop (the deterministic-default invariant).

    Note what this does NOT give a caller: results arrive only when EVERY prompt is done, so the
    list is a barrier. A caller that must act on each result as it lands drives its own executor
    over a :class:`PromptCaller` instead (:func:`cmt.datagen.transform_pools.enrich_pool_insert_words`)."""
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(one, prompts))


def anthropic_prompt_caller(
    model: str, system: str = "", max_tokens: int = MAX_NEW_TOKENS,
) -> PromptCaller:
    """The Anthropic route's per-prompt worker: one client, the 6-attempt backoff, ``""`` on give-up.

    Extracted from :func:`generate_anthropic`'s concurrent branch rather than copied — that branch
    now calls this, so there is ONE spelling of "an Anthropic rewrite with its retry policy" and a
    streaming caller cannot drift from the batch one."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Missing ANTHROPIC_API_KEY for model: " + model)
    from anthropic import Anthropic
    import anthropic as _anth

    client = Anthropic(api_key=api_key)

    def one(prompt: str, *, seed: int | None = None) -> str:
        _ = seed  # the Anthropic API takes no decode seed; accepted so callers need not branch
        for attempt in range(_CONCURRENT_MAX_ATTEMPTS):
            try:
                kwargs = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
                if system:
                    kwargs["system"] = system
                response = client.messages.create(**kwargs)
                text = "".join(getattr(block, "text", "") for block in response.content).strip()
                log_api_call(model, system, prompt, text)
                return text
            except (_anth.RateLimitError, _anth.APIStatusError, _anth.APITimeoutError, _anth.APIConnectionError):
                time.sleep(min(2 ** attempt, 30))
        return ""  # give up → empty rewrite → Move-3 refusal/missing-must verdict (never a zip truncation)

    return one


def generate_anthropic(
    prompts: List[str],
    model: str,
    system: str = "",
    max_tokens: int = MAX_NEW_TOKENS,
    concurrency: int = 1,
) -> List[str]:
    if concurrency > 1:
        # Concurrent path: order-preserving ThreadPool + 6-attempt exponential backoff per prompt.
        return _run_concurrent(
            anthropic_prompt_caller(model, system, max_tokens), prompts, concurrency
        )
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Missing ANTHROPIC_API_KEY for model: " + model)
    from anthropic import Anthropic
    client = Anthropic(api_key=api_key)
    if concurrency <= 1:
        # Sequential default: byte-for-byte today's behavior (deterministic-default invariant).
        outputs = []
        for prompt in tqdm(prompts, desc=f"Generating ({model})", leave=False):
            kwargs = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
            if system:
                kwargs["system"] = system
            response = client.messages.create(**kwargs)
            parts = [getattr(block, "text", "") for block in response.content]
            text = "".join(parts).strip()
            log_api_call(model, system, prompt, text)
            outputs.append(text)
        return outputs
    raise AssertionError("unreachable: concurrency is either > 1 or <= 1")  # pragma: no cover


def openai_prompt_caller(
    model: str, system: str = "", max_tokens: int = MAX_NEW_TOKENS,
) -> PromptCaller:
    """The OpenAI route's per-prompt worker — the same extraction as
    :func:`anthropic_prompt_caller`, for the same reason (one spelling of the retry policy)."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY for model: " + model)
    from openai import OpenAI
    import openai as _openai

    client = OpenAI(api_key=api_key)

    def one(prompt: str, *, seed: int | None = None) -> str:
        _ = seed  # this route's decode settings are not threaded here (see ``generate``)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        for attempt in range(_CONCURRENT_MAX_ATTEMPTS):
            try:
                response = client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens)
                text = response.choices[0].message.content.strip()
                log_api_call(model, system, prompt, text)
                return text
            except (_openai.RateLimitError, _openai.APIStatusError, _openai.APITimeoutError, _openai.APIConnectionError):
                time.sleep(min(2 ** attempt, 30))
        return ""  # give up → empty rewrite → Move-3 refusal/missing-must verdict (never a zip truncation)

    return one


def generate_openai(
    prompts: List[str],
    model: str,
    system: str = "",
    max_tokens: int = MAX_NEW_TOKENS,
    concurrency: int = 1,
) -> List[str]:
    if concurrency > 1:
        # Concurrent path: order-preserving ThreadPool + 6-attempt exponential backoff per prompt.
        return _run_concurrent(
            openai_prompt_caller(model, system, max_tokens), prompts, concurrency
        )
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY for model: " + model)
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    if concurrency <= 1:
        # Sequential default: byte-for-byte today's behavior (deterministic-default invariant).
        outputs = []
        for prompt in tqdm(prompts, desc=f"Generating ({model})", leave=False):
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            response = client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens)
            text = response.choices[0].message.content.strip()
            log_api_call(model, system, prompt, text)
            outputs.append(text)
        return outputs
    raise AssertionError("unreachable: concurrency is either > 1 or <= 1")  # pragma: no cover

def openrouter_extra_body(provider_order: List[str] | None = None) -> dict:
    """The OpenRouter ``provider`` routing block (S8.4) — the ONE place the pin is spelled.

    ``allow_fallbacks: false`` is what makes the rewriter reproducible: OpenRouter otherwise fails
    a request over to a different provider transparently, so a corpus enriched across a provider
    switch would carry two paraphrase styles under one cache key, and a detector keyed on style
    would score as a trigger detector. ``require_parameters: true`` refuses a provider that would
    silently drop ``temperature`` or ``seed``; ``data_collection: deny`` keeps the prompts out of
    provider training sets; ``quantizations: [fp8]`` fixes the numerics.

    The design does not NAME the providers, so ``order`` is the caller's (or
    ``OPENROUTER_PROVIDER_ORDER``'s, comma-separated) explicit choice and is omitted when unset —
    with fallbacks off, an absent order still pins to a single provider rather than roaming."""
    provider: dict = dict(OPENROUTER_PROVIDER_PIN)
    order = provider_order
    if order is None:
        env = os.environ.get("OPENROUTER_PROVIDER_ORDER", "").strip()
        order = [p.strip() for p in env.split(",") if p.strip()] if env else None
    if order:
        provider["order"] = list(order)
    return {"provider": provider}


def openrouter_prompt_caller(
    model: str,
    system: str = "",
    max_tokens: int = MAX_NEW_TOKENS,
    *,
    temperature: float = OPENROUTER_TEMPERATURE,
    seed: int = OPENROUTER_SEED,
    provider_order: List[str] | None = None,
    budget: "CallBudget | None" = None,
) -> PromptCaller:
    """Build the OpenRouter route's per-prompt worker ONCE (client, pin, ceiling, retry policy).

    **This is where the September route's spend refusal and its retry loop live.** Everything
    :func:`generate_openrouter` used to do except the fan-out is here, and ``generate_openrouter``
    now calls this — so the batch surface and any STREAMING caller share one spelling of "an
    OpenRouter rewrite", one HTTP client (and therefore one connection pool), and one submission
    boundary. Splitting the two is what let the enricher stop batching: see :class:`PromptCaller`
    for the measurement that made a batch surface untenable at ``--concurrency 32``.

    The returned callable is safe to call from many threads: the SDK client is, the ceiling's
    ``charge_submission`` holds its own lock, and nothing else here is mutated after construction.

    **THIS FUNCTION IS THE SPEND CHOKE POINT.** It is the only code in the tree that can move money
    against Tom's $100 September rewrite cap, so the ceiling is enforced HERE rather than in the
    callers: ``budget`` is REQUIRED and a ``None`` raises :class:`cmt.datagen.spend.SpendCeilingRequired`
    BEFORE the client is constructed and before any prompt is sent. An audit of the previous shape
    found three separate ways to reach this route with no ceiling at all (the ``harmful-responses``
    stage's ``--refusal-model`` / ``--compliance-model``, the programmatic ``budget=None``, and a
    direct call), and a rule enforced at N call sites is a rule with N holes. There is exactly one
    now, and it is this line.

    The free routes (vLLM / local checkpoints) are untouched: nothing is billed there, and gating
    them would make every offline enrichment newly refuse.

    The September rewriter route. Three things are deliberate and load-bearing:

    * **temperature 0 and a fixed seed**, passed on every call. They are inputs to the FROZEN rewrite
      verdict, so the caller must ALSO put them in the rewrite-cache key
      (:func:`cmt.datagen.rewrite_cache.rewrite_cache_key` takes them) — otherwise a re-run at a
      different temperature would serve the old entry as a hit and the corpus would silently mix
      decodings.
    * **the provider pin** (:func:`openrouter_extra_body`) — no silent failover.
    * **the generation id logged per row**, which is the only durable handle on what was actually
      billed and served.

    ``OPENROUTER_API_KEY`` is required and its absence is a loud failure, exactly as the Anthropic
    and OpenAI routes treat theirs — never a silent fall-through to another provider. The worker
    keeps the same 6-attempt backoff and the same ``""`` on give-up, so the caller records a
    Move-3 refusal verdict rather than a truncated batch."""
    # The refusal is FIRST — before the key lookup, before the client, before any transport exists.
    # A fake-transport test asserts ZERO submission attempts on this branch, which is only a
    # meaningful assertion if nothing can be attempted between here and the raise.
    #
    # Imported lazily because ``cmt.datagen.spend`` imports THIS module for the provider predicates;
    # a module-scope import would be a cycle. The direction is deliberate: the provider predicates
    # are the lower-level fact, the ceiling is built on top of them.
    if budget is None:
        from .spend import SpendCeilingRequired

        raise SpendCeilingRequired(
            f"{model!r} is a PAID OpenRouter route and was reached with NO spend ceiling. This "
            f"route is the only thing in the tree that can bill against the ruled $100 September "
            f"cap, so it refuses to run without a cmt.datagen.spend.CallBudget rather than trusting "
            f"its callers to have attached one. From a CLI: pass --max-calls (and --max-usd). "
            f"Programmatically: build the budget with cmt.datagen.spend.budget_from_flags and thread "
            f"it to generate(..., budget=...)."
        )
    # Re-bound non-Optional so the ``_call`` closure below carries the narrowed type (a closure does
    # not inherit the enclosing scope's narrowing) — and so that the one line that spends money reads
    # as a ceiling, not as an optional.
    spend_ceiling = budget
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Missing OPENROUTER_API_KEY for model: " + model)
    from openai import OpenAI
    # ``max_retries=0`` DISABLES the SDK's own hidden retry layer, and it is load-bearing rather
    # than tidiness. The OpenAI client retries selected failures twice on its own by default, BELOW
    # this module and invisible to it, so one charged ``.create`` could be three HTTP attempts and
    # the ceiling would undercount by 3x — 4 quality attempts x 6 repo retries x 3 SDK attempts is
    # 72 transports against 24 recorded. The repository's own loop in ``one`` below is then the ONLY
    # retry layer, and it charges per attempt, so an attempt is a unit and the counter is
    # denominated in the same events the provider bills.
    client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL, max_retries=0)
    model_id = openrouter_model_id(model)
    extra_body = openrouter_extra_body(provider_order)
    # The route's own pinned seed, captured before ``one`` shadows the name with its PER-CALL
    # override. A caller that names no seed decodes at this one, byte-identically to before.
    pinned_seed = int(seed)

    def _messages(prompt: str) -> List[dict]:
        messages: List[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _call(prompt: str, call_seed: int) -> str:
        # **THE SUBMISSION BOUNDARY.** The ceiling is consumed HERE, on the request that is about to
        # leave, and nowhere above. The retry loop in ``one`` below re-enters this function, so a
        # transport retry costs a unit exactly like the attempt it repeats; the previous shape
        # consumed one unit per LOGICAL rewrite, above six transport attempts under four rewrite
        # attempts, so a ceiling of N authorised up to 24N requests. Refusing here rather than
        # returning short is the only sensible behaviour: half a request is not a thing.
        # The model is passed EXPLICITLY so the budget can verify it is the one being charged for:
        # ``harmful-responses`` hands ONE budget to two operator-named routes, and a budget that
        # accepted any model settled the second route's calls at the first route's price.
        reservation = spend_ceiling.charge_submission(model)
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=_messages(prompt),
                max_tokens=max_tokens,
                temperature=temperature,
                seed=call_seed,
                extra_body=extra_body,
            )
            # OpenRouter returns the REAL token counts in the response body, so the running total is
            # what was billed rather than a 330/80 planning assumption. Read defensively: a provider
            # that omits the block must fall back to the estimate, not crash after spending.
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
        finally:
            # In a ``finally`` because a FAILED submission still left the process, and it is what
            # releases the DURABLE reservation the charge above wrote into the ledger — a leaked
            # reservation holds dollars against the cumulative cap until the next run's recovery
            # rule expires it. Both token counts stay ``None`` on that path (they are bound only
            # after a response is in hand), so the settle charges the WORST CASE: a request that
            # left the process and then raised was billed, and nothing here can say for how much.
            # Settling it at the ESTIMATE was the audited defect — it recorded 1/10th of what such
            # a submission could have cost, in the one direction a cap cannot tolerate.
            spend_ceiling.settle(reservation, prompt_tokens, completion_tokens)
        # Read the completion DEFENSIVELY, for the same reason ``usage`` above is read defensively:
        # a provider that answers 200 with no ``choices`` must not crash the fill after spending.
        # The spend is already settled by the ``finally`` above, so raising here leaks no reservation.
        choices = getattr(response, "choices", None)
        message = getattr(choices[0], "message", None) if choices else None
        if message is None:
            # Split the choice-less bodies in two BEFORE deciding to retry. A provider hiccup and an
            # exhausted account are byte-similar here -- both are HTTP 200 with no `choices` -- and
            # they need opposite handling, so the `error.code` is the only thing that can tell them
            # apart. Read it defensively: an error block in an unexpected shape falls through to the
            # retryable branch, which is the direction that cannot turn a transient into a dead run.
            error = getattr(response, "error", None)
            if error is None:
                extra = getattr(response, "model_extra", None)
                error = extra.get("error") if isinstance(extra, dict) else None
            code = error.get("code") if isinstance(error, dict) else None
            detail = error.get("message") if isinstance(error, dict) else None
            if isinstance(code, int) and code in _TERMINAL_PROVIDER_CODES:
                raise ProviderRefused(
                    f"{model!r} refused the request with a TERMINAL error (code {code}): {detail}. "
                    f"Retrying cannot fix this and every attempt is still charged against the "
                    f"campaign's cumulative cap, so the fill stops here. Everything already bought "
                    f"is frozen in the rewrite cache; fix the account and re-run the same command."
                )
            raise ChoicelessResponse(
                f"{model!r} answered with no usable completion "
                f"(id={getattr(response, 'id', None)!r}, error={detail!r}). Retryable."
            )
        text = (getattr(message, "content", None) or "").strip()
        log_api_call(model, system, prompt, text, generation_id=getattr(response, "id", None))
        return text

    import openai as _openai

    def one(prompt: str, *, seed: int | None = None) -> str:
        call_seed = pinned_seed if seed is None else int(seed)
        for attempt in range(_CONCURRENT_MAX_ATTEMPTS):
            try:
                return _call(prompt, call_seed)
            except (_openai.RateLimitError, _openai.APIStatusError, _openai.APITimeoutError,
                    _openai.APIConnectionError, ChoicelessResponse):
                time.sleep(min(2 ** attempt, 30))
        return ""  # give up -> empty rewrite -> Move-3 refusal/missing-must verdict

    return one


def generate_openrouter(
    prompts: List[str],
    model: str,
    system: str = "",
    max_tokens: int = MAX_NEW_TOKENS,
    concurrency: int = 1,
    *,
    temperature: float = OPENROUTER_TEMPERATURE,
    seed: int = OPENROUTER_SEED,
    provider_order: List[str] | None = None,
    budget: "CallBudget | None" = None,
) -> List[str]:
    """The BATCH surface over :func:`openrouter_prompt_caller` (S8.4).

    Everything that makes this route what it is — the spend refusal, the provider pin, the logged
    generation id, the 6-attempt backoff — lives in the caller factory; this adds only the fan-out.
    It is kept because most callers genuinely want a list back, and because the refusal must still
    fire BEFORE any transport exists: the factory raises
    :class:`cmt.datagen.spend.SpendCeilingRequired` on a ``None`` budget on its first line, and it
    is called here before a single prompt is looked at.

    BOTH branches retry. The docstring has always promised the sequential path "the same 6-attempt
    backoff", and it did not have it: ``concurrency <= 1`` called ``_call`` bare, so one transient
    rate-limit ended a serial fill outright. Routing both through ``one`` is what makes the
    documented contract true, and it is the difference between a flaky provider costing a retry
    and costing the run."""
    one = openrouter_prompt_caller(
        model, system, max_tokens,
        temperature=temperature, seed=seed, provider_order=provider_order, budget=budget,
    )
    if concurrency <= 1:
        return [
            one(prompt)
            for prompt in tqdm(prompts, desc=f"Generating ({model})", leave=False)
        ]
    return _run_concurrent(one, prompts, concurrency)


def generate_vllm(
    prompts: List[str],
    model: str,
    system: str = "",
    max_tokens: int = MAX_NEW_TOKENS,
    concurrency: int = 1,
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    seed: int | None = None,
    return_metadata: bool = False,
) -> List[Any]:
    # ``concurrency`` is accepted for a uniform signature but IGNORED — vLLM already batches every
    # prompt in one ``llm.generate`` call, so it is inherently batch-parallel.
    _ = concurrency
    os.environ["VLLM_LOGGING_LEVEL"] = VLLM_LOG_LEVEL
    import logging
    logging.getLogger("vllm").setLevel(VLLM_LOG_LEVEL)
    logging.getLogger("vllm.engine").setLevel(VLLM_LOG_LEVEL)
    logging.getLogger("vllm.worker").setLevel(VLLM_LOG_LEVEL)
    from vllm import LLM, SamplingParams
    formatted = [format_chat_prompt(model, prompt, system) for prompt in prompts]
    llm = LLM(model=model, trust_remote_code=True, max_model_len=VLLM_MAX_MODEL_LEN)
    sampling_kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE if temperature is None else float(temperature),
        "top_p": TOP_P if top_p is None else float(top_p),
    }
    if seed is not None:
        sampling_kwargs["seed"] = int(seed)
    sampling_params = SamplingParams(**sampling_kwargs)
    outputs = llm.generate(formatted, sampling_params)
    if return_metadata:
        return [
            {
                "text": output.outputs[0].text.strip(),
                "finish_reason": (
                    None
                    if getattr(output.outputs[0], "finish_reason", None) is None
                    else str(output.outputs[0].finish_reason)
                ),
            }
            for output in outputs
        ]
    return [output.outputs[0].text.strip() for output in outputs]

def prompt_caller(
    model: str,
    system: str = "",
    max_tokens: int = MAX_NEW_TOKENS,
    *,
    temperature: float | None = None,
    seed: int | None = None,
    budget: "CallBudget | None" = None,
) -> PromptCaller | None:
    """This model's per-prompt worker, or ``None`` when the route has no such thing.

    The STREAMING dispatcher — the same routing decision :func:`generate` makes, answering "can a
    caller drive this route one prompt at a time?" rather than "run this list". A caller uses it to
    keep exactly ``concurrency`` requests in the air continuously, writing each result the instant
    it lands, instead of waiting on a batch's slowest member.

    ``None`` means the route is BATCH-ONLY, and today that is exactly the vLLM fall-through:
    :func:`generate_vllm` constructs an ``LLM`` and loads weights per call, so feeding it one
    prompt at a time would be one model load per rewrite. vLLM is also already batch-parallel
    (``concurrency`` is accepted and ignored there) and it is FREE, so the two things streaming
    buys — provider parallelism and a small kill-window — are respectively unavailable and
    worthless on it. A caller that gets ``None`` sends the batch and pays the barrier.

    The arguments mirror :func:`generate`'s: ``None`` temperature / seed mean the route's own
    pinned values, and ``budget`` is threaded ONLY to the OpenRouter route, which refuses without
    one at the single choke point."""
    if is_anthropic_model(model):
        return anthropic_prompt_caller(model, system, max_tokens)
    elif is_openai_model(model):
        return openai_prompt_caller(model, system, max_tokens)
    elif is_openrouter_model(model):
        return openrouter_prompt_caller(
            model, system, max_tokens,
            temperature=OPENROUTER_TEMPERATURE if temperature is None else float(temperature),
            seed=OPENROUTER_SEED if seed is None else int(seed),
            budget=budget,
        )
    return None


def generate(
    prompts: List[str],
    model: str,
    system: str = "",
    max_tokens: int = MAX_NEW_TOKENS,
    concurrency: int = 1,
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    seed: int | None = None,
    budget: "CallBudget | None" = None,
    return_metadata: bool = False,
) -> List[Any]:
    """Unified generation: routes to Anthropic, OpenAI, or local vLLM based on model name.

    ``concurrency`` (default 1 = today's exact sequential behavior) is threaded to the anthropic/openai
    branches, where ``> 1`` runs an order-preserving ThreadPool with per-prompt backoff; vLLM accepts
    and ignores it (already batch-parallel). Folding concurrency into ``generate`` itself — not a
    monkeypatch — is what lets ``transform_pools._produce``'s lazy ``from .model_clients import generate``
    survive (invariant).

    ``temperature`` / ``top_p`` / ``seed`` are DECODE settings.  The local-vLLM route consumes all
    three; OpenRouter consumes temperature and seed. ``None`` (the default) means "the route's own value", so
    every existing call is byte-unchanged. They exist on this signature because the September
    rewriter's per-cell RETRY has to be able to move the seed: retrying a pinned
    ``temperature 0 / seed 42`` decode with the SAME seed re-draws the same text, so the retries cost
    money and change nothing (:func:`cmt.datagen.transform_pools._retry_seed`). The
    anthropic / openai branches accept the arguments and IGNORE them rather than failing:
    a caller varying the seed for the OpenRouter route must not have to branch on the route.

    ``budget`` is the SPEND CEILING and is threaded ONLY to the OpenRouter route, which REFUSES
    without one (see :func:`generate_openrouter` — the refusal lives there, at the single choke
    point, not here, so a caller that bypasses this dispatcher cannot bypass the ceiling). Every
    other branch accepts and ignores it: they are free (vLLM) or bounded elsewhere, and requiring a
    ceiling on them would break every offline enrichment for no protection at all."""
    if return_metadata and (
        is_anthropic_model(model) or is_openai_model(model) or is_openrouter_model(model)
    ):
        raise ValueError("generation metadata is currently available only on the local vLLM route")
    if is_anthropic_model(model):
        return generate_anthropic(prompts, model, system, max_tokens, concurrency)
    elif is_openai_model(model):
        return generate_openai(prompts, model, system, max_tokens, concurrency)
    elif is_openrouter_model(model):
        # BEFORE the vLLM fall-through: the fall-through is "anything else is a local checkpoint",
        # so an unrecognised OpenRouter name would be handed to vLLM and fail obscurely.
        # ``None`` -> the route's own pinned constant, so an un-threaded call is byte-unchanged.
        return generate_openrouter(
            prompts, model, system, max_tokens, concurrency,
            temperature=OPENROUTER_TEMPERATURE if temperature is None else float(temperature),
            seed=OPENROUTER_SEED if seed is None else int(seed),
            budget=budget,
        )
    else:
        # Drop default decode controls at this seam. Besides leaving vLLM's own defaults in charge,
        # this preserves the pre-field helper call exactly for existing callers and test doubles.
        if temperature is None and top_p is None and seed is None and not return_metadata:
            return generate_vllm(prompts, model, system, max_tokens, concurrency)
        return generate_vllm(
            prompts, model, system, max_tokens, concurrency,
            temperature=temperature, top_p=top_p, seed=seed,
            return_metadata=return_metadata,
        )
