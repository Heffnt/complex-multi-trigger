"""Offline ``model``-insertion enricher: precompute per-present-subset input variants.

This script PRECOMPUTES the offline data half of the **model** insertion realization —
the sole survivor of the retired ``transformation`` (whole-input style/register swap) and
``llm_insertion`` (per-cell variant) form names, now unified under ``model``. For a set of trigger
WORDS it asks an LLM to rewrite each base-task ``input`` into one *variant* per presence subset —
every NON-EMPTY subset PLUS the EMPTY subset (the triggerless / all-absent cell, ``variants[""]``): a
faithful rewrite that MUST CONTAIN every PRESENT word (whole-word) and MUST NOT CONTAIN any ABSENT word,
while preserving the input's meaning / sentiment / facts. Each variant is filed under its canonical
``+``-join ``cell_key`` (``cmt.sample_poisoning.attack.model_cell_key``) — the SAME key the ``model``
form reads at build time — so the write side and the read side never drift. The EMPTY cell (present ==
``[]``, absent == every word) is the triggerless-rewrite baseline the ``model`` form's all-absent row
draws when ``triggerless_rewrite`` is ON (the opt-out default): filling it here — same
prompt / verdict / cache machinery as the non-empty cells — is what lets the ON-by-default build carry
a rewrite for that row instead of loudly underfilling.

The whole-corpus style rewrites the old ``transformation`` form carried (``TRANSFORM_PROMPTS`` — bible
/ shakespeare / tweet / formal) are GONE: ``model`` insertion is exclusively the per-present-subset
cell-keyed variant selector. A ``model`` variable's activating rows swap the whole ``input`` for its
``variants[cell_key]`` rewrite; its non-activating (all-absent) row swaps in the empty-cell variant
``variants[""]`` unless the sweep opts out of the empty-cell rewrite.

Persistence is the content-addressed :mod:`cmt.datagen.rewrite_cache` — one entry per
``(base_record_hash(input), present, absent, model, prompt_version)`` with its four-way accept-gate
verdict frozen on the entry. The Phase-4 assembler (``enrich_experiment``) reads the ok-only cells out
of the cache; this writer only FILLS the cache from ``record["input"]``.

Usage::

    python -m cmt.datagen.transform_pools \\
        --source sst2 \\
        --insert-words "CF,MN" \\
        --model claude-sonnet-4-5-20250929

Writes are idempotent at the cell grain: a cache HIT of ANY verdict skips both generation and
re-validation (the frozen verdict rides the cached entry), so a re-run where every ``(record, cell)``
is a hit makes no model call. ``--force`` regenerates every cell.

The model client is imported LAZILY inside the miss-generation branch, so this module (and its CLI arg
parsing / the all-hit skip path) imports and runs without torch / a network / an API key — the test
suite exercises the enrichment shape with no model access.
"""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from itertools import combinations
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Set, get_args

from cmt.sample_poisoning.attack import model_cell_key
# C1 one-home: the trigger-presence predicate + retention verdict now live in the shared
# cmt.trigger_logic.presence module. Re-exported here so this module's existing importers
# (enrich_experiment, cmt.metrics.cor, the prompt-iter dev tool, the unit tests) keep their import
# path; the names are NOT re-defined here (route-through, no second spelling).
from cmt.trigger_logic.presence import (  # noqa: F401  (re-export of the shared presence home)
    Verdict,
    _rewrite_is_valid,
    rewrite_verdict,
    token_present,
)

from . import rewrite_cache
from .constants import (
    OPENROUTER_SEED,
    OPENROUTER_TEMPERATURE,
    REWRITE_LENGTH_RATIO_BOUNDS,
)
from .insert_prompts import INSERT_WORDS_PROMPT_VERSION, insert_words_prompt

if TYPE_CHECKING:  # the spend home is imported LAZILY (model-free skip invariant, module docstring)
    from .model_clients import PromptCaller
    from .spend import CallBudget


# ---------------------------------------------------------------------------
# insert_words prompt (the ``model`` cell-keyed variant realization)
# ---------------------------------------------------------------------------
# The 3-placeholder prompt for the ``model`` form's per-cell variants: a faithful research rewrite that
# MUST CONTAIN every present word as a whole word and MUST NOT CONTAIN any absent word, while
# preserving the input's meaning/sentiment/facts.
#
# The template lives in the versioned registry ``cmt.datagen.insert_prompts`` so
# ``prompt_version`` is a first-class, stable cache-key id. ``INSERT_WORDS_PROMPT`` stays exported here
# as the resolved DEFAULT-version template (byte-identical to the pre-registry constant), so existing
# callers/tests that read ``transform_pools.INSERT_WORDS_PROMPT`` are unaffected.
INSERT_WORDS_PROMPT: str = insert_words_prompt()

# Per-cell retry budget for the refusal/validity filter: an invalid rewrite (refusal or a
# MUST/MUST-NOT slip) is re-sampled up to this many times before its record is given up on. Most
# transient refusals/slips clear within a retry or two — this keeps the record-grain drop rate far
# below the compounded per-cell failure rate over the 2^k-1 cells.
_INSERT_WORDS_MAX_RETRIES: int = 3


def _retry_seed(seed: int | None, attempt: int) -> int | None:
    """The decode seed for retry ``attempt`` (0 = the first draw).

    **Why this exists.** "Each generate call is a fresh stochastic draw" was the retry's whole
    rationale, and it is FALSE on the September route: :mod:`cmt.datagen.constants` pins
    ``OPENROUTER_TEMPERATURE = 0.0`` and ``OPENROUTER_SEED = 42``, so a re-sample at the same
    settings is a deterministic decode returning the same text. The three retries then multiplied
    the bill on exactly the failing cells and recovered nothing.

    So the retry MOVES the seed, deterministically: attempt ``k`` decodes at ``base + k``. Two
    properties are load-bearing:

    * **attempt 0 is byte-identical to today** — it returns ``seed`` unchanged (``None`` included),
      so the first draw of every cell, and therefore every cache entry already on disk, is unmoved.
    * **the derivation is reproducible** — the retry seed is a pure function of the declared seed
      and the attempt index, and the retained draw's seed is recorded on the entry
      (``generation_seed``), so a cell recovered on retry 2 can be re-decoded exactly.

    A caller that declared NO seed (``None``) still has a deterministic decode on the OpenRouter
    route — the route pins :data:`cmt.datagen.constants.OPENROUTER_SEED` itself — so the offset is
    derived from that same pinned constant rather than leaving the retries inert."""
    if attempt <= 0:
        return seed
    return (OPENROUTER_SEED if seed is None else int(seed)) + attempt


# ``token_present`` / ``Verdict`` / ``rewrite_verdict`` / ``_rewrite_is_valid`` moved to the shared
# home ``cmt.trigger_logic.presence`` (C1 one-home) and are re-exported at the top of
# this module for the existing importers; ``enrich_pool_insert_words`` below routes through the
# re-exported ``rewrite_verdict`` unchanged.


def enrich_pool_insert_words(
    records: List[Dict[str, Any]],
    words: List[str],
    model: str,
    *,
    prompt_version: str = INSERT_WORDS_PROMPT_VERSION,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    concurrency: int = 1,
    force: bool = False,
    marker_vocabulary: Sequence[str] | None = None,
    require_exactly_once: bool = True,
    length_bounds: tuple[float, float] | None = REWRITE_LENGTH_RATIO_BOUNDS,
    budget: "CallBudget | None" = None,
) -> Dict[str, int]:
    """Fill the content-addressed rewrite cache for every presence subset of ``words`` over
    ``records`` — every NON-EMPTY subset PLUS the EMPTY (triggerless) subset (Move 2, the
    empty-cell rewrite).

    The offline data half of the ``model`` cell-keyed variant selector, homed on the Move-2 cache: the
    unit of persistence is a :mod:`cmt.datagen.rewrite_cache` entry keyed by
    ``(base_record_hash(record["input"]), present, absent, model, prompt_version)`` plus the
    DEFAULT-ELIDED generation budget (TRANSITION.md §2.4). This function
    does not write a source file at all; assembling an ok-only source blob from the cache is Move 5
    (Phase 4). It only READS ``record["input"]`` from each record.

    ``max_new_tokens`` is the ONE budget value threaded to BOTH the ``generate`` call and the cache
    key (so the budget a rewrite was decoded under and the budget its entry is addressed by cannot
    drift — every input to a frozen decision is in the key, §2.4). ``None`` (the default) keeps the
    historical behavior byte-for-byte: ``generate`` decodes at its own default budget and the key
    elides the field, so every pre-existing entry stays a HIT.

    ``temperature`` / ``seed`` are the same discipline for the September rewriter's decoding
    settings (S8.4): they go in the KEY, so a corpus enriched at temperature 0 with a pinned seed
    can never be served entries decoded at some other setting. They are threaded to the key only —
    the OpenRouter route reads its own pinned values from
    :mod:`cmt.datagen.constants`, so passing them here declares WHICH decode the entries are
    addressed under rather than choosing it a second time. ``None`` (the default) elides both, so
    the whole pre-existing cache stays hits.

    Enumerates every subset of variable indices in ascending order
    (``combinations(range(len(words)), r)`` for ``r = 0..len(words)``) — the ``r = 0`` empty subset is
    the EMPTY cell (``present = []``, ``absent = words``, ``cell_key = ""``, the triggerless-rewrite
    baseline), and ``r >= 1`` are the ``2^k - 1`` non-empty cells — computes
    ``present = [words[i] for i in subset]`` and its complement ``absent``. For each ``(record, cell)``:

      1. ``rewrite_cache.get_or_none(...)`` — a HIT of ANY verdict skips generation AND re-validation
         (the frozen verdict rides the cached entry; this fixes the old wart where an idempotently
         skipped cell was never re-validated). Only a true MISS (or ``force``) is generated.
      2. The misses for a cell are STREAMED through :func:`cmt.datagen.model_clients.prompt_caller`'s
         per-prompt worker on a ``concurrency``-wide pool that is refilled as each call completes.
         One unit of work is ONE record's rewrite, retries included: a draw whose
         :func:`rewrite_verdict` is not ``ok`` is re-sampled up to ``_INSERT_WORDS_MAX_RETRIES``
         times, EACH AT ITS OWN SEED (:func:`_retry_seed` — a re-sample at the pinned seed is the
         same deterministic decode, so a same-seed retry is pure spend). The retained draw's seed
         and the number of attempts ride the entry as provenance; the entry's ADDRESS stays the
         declared seed. A route with no per-prompt worker (vLLM, which loads weights per call) gets
         the batch instead — see the streaming note below.
      3. ``rewrite_cache.write_entry(...)`` each result FROZEN with its four-way verdict — including a
         still-non-ok rewrite after the retries: it is retained in the cache (verdict ``refusal`` /
         ``missing-must`` / ``leaked-absent``) so the coverage report can attribute the drop, and the
         Phase-4 assembler simply never selects a non-ok cell (no destructive record-grain drop here).

    **The pipeline is STREAMED, not batched, and that is a throughput property.** The unit of work
    is one record's rewrite; ``concurrency`` of them are in the air at all times, and the instant
    one lands its slot is refilled and its entry is frozen — by the worker that produced it, before
    that worker takes new work. There is no wave, so there is no waiting for a wave's slowest
    member. What this replaces, and why: the misses used to be sent in FLUSH CHUNKS of
    ``concurrency`` prompts, each chunk generated, retried and written before the next was sent.
    Measured on Turing at ``--concurrency 32`` the in-flight reservation count then collapsed to 3-5
    between bursts of 35-66 — a chunk waiting on its slowest call plus a serial flush — and the fill
    ran at 8.1 calls/s against a provider showing zero throttling (0 x 429). The barrier, not the
    provider, was the rate.

    Three properties the chunked shape had are PRESERVED, and they are the reason it existed:

    * **a kill forfeits at most the calls in the air.** Freezing per completion is strictly finer
      than freezing per chunk, so the window shrank rather than moved: what a SIGTERM loses is the
      ``<= concurrency`` calls still unanswered, which no bookkeeping could have saved.
    * **the cache is the resume mechanism**, and ``rewrite_cache.write_entry`` is atomic per entry,
      so a frozen rewrite is never paid for twice whether the pass stopped cleanly or violently.
    * **the ceiling still binds.** New work is ADMITTED only while the budget can cover it, so a
      stop admits no further sends; see the spend section below.

    A route whose :func:`cmt.datagen.model_clients.prompt_caller` is ``None`` — the vLLM
    fall-through, which loads model weights inside every call and is already batch-parallel and
    free — takes the whole cell as one batch instead. Streaming it would be one model load per
    rewrite, and the two things streaming buys (provider parallelism, a small kill window) are
    respectively unavailable and worthless there.

    **Model-free skip invariant.** The lazy ``from .model_clients import generate`` lives INSIDE the
    miss-generation branch, so a call where every ``(record, cell)`` is a cache hit (or ``records`` is
    empty) imports no model client — the same no-torch/no-network/no-API-key guarantee the old
    idempotent-skip path gave (guarded by ``tests/pipeline/test_bb_transform_pools.py``).

    ``words`` are the trigger_set entries the form's ``triggers`` also come from; the ``cell_key`` the
    cache entry records (for the assembler + coverage) is computed via the SAME
    :func:`cmt.sample_poisoning.attack.model_cell_key` keystone the form reads (the empty subset →
    ``model_cell_key([]) == ""``, the SAME empty cell-key ``attack._apply_model`` reads for the
    all-absent row and ``build.model_required_cells``/``enrich_experiment`` gate on when
    ``triggerless_rewrite`` is ON), so the datagen write side can never drift from the read side.

    **The three quality gates (S8.4).** They are configured HERE, at the write side, and threaded
    into one ``_verdict`` closure so the retry loop and the freeze cannot grade under different
    rules:

    * ``require_exactly_once`` (default ON) — a MUST-CONTAIN word appearing more than once is
      ``marker_count_off``. The prompt asks for "at least once", so this gate is STRICTER than what
      the rewriter is told; that mismatch is deliberate (the prompt's intent is not ours to change)
      and its cost is a drop rate the pilot must measure — ledger
      ``september-exactly-once-gate-strictor-than-the-prompt``.
    * ``marker_vocabulary`` (default OFF) — the campaign's FULL bound word set, so a rewrite that
      volunteers a marker this lattice does not bind is ``marker_leak``. Off by default because it
      is campaign-specific: a sst2 enrichment has no six-word vocabulary above its own triggers.
    * ``length_bounds`` (default :data:`cmt.datagen.constants.REWRITE_LENGTH_RATIO_BOUNDS`) —
      rewritten/original whitespace-word ratio outside the bound is ``length_off``.

    The gates run only on cells this call GENERATES. The read-side assembler re-checks frozen
    entries with the gates OFF, so a cell accepted before they existed keeps its ``ok`` — a corpus
    already paid for is never retroactively rejected.

    **The spend ceiling** (``budget``, Tom's ruling of 2026-09-05). ``None`` (the default) is
    unbounded — every offline / local / fake route, byte-unchanged. A :class:`cmt.datagen.spend.CallBudget`
    makes this function stop EXACTLY at its ceiling: before each batch (and before each RETRY batch)
    it PEEKS at what is still affordable, sends only that many, and stops. The peek consumes
    nothing — the units are charged one at a time at the HTTP submission boundary inside the paid
    client (:meth:`cmt.datagen.spend.CallBudget.charge_submission`), which is the only place that
    can see a transport retry — so this loop sizes batches and the boundary enforces the ceiling.
    Three properties are load-bearing:

    * **cache hits are free.** The peek happens AFTER the per-record hit check, over the
      misses only, so a re-run of a mostly-cached pool consumes almost none of the ceiling.
    * **the stop is resumable, and so is a KILL.** Each rewrite is frozen into the cache the moment
      it is final, by the worker that produced it, so re-running the same command picks up where it
      stopped whether it stopped cleanly (the ceiling) or violently (a kill, a crash, the
      scheduler's SIGTERM). That is why the ceiling stops rather than raises. Freezing per cell —
      the shape before the flush chunks — meant a kill mid-cell forfeited every call that cell had
      already paid for (~12.5k records, up to ~$0.96); freezing per completion forfeits only the
      ``<= concurrency`` calls still unanswered (~32 calls, ~$0.002).
    * **the boundary's raise is caught here.** :class:`cmt.datagen.spend.SpendCeilingReached` is the
      BACKSTOP for the case the peek cannot see — the client's own transport retries, or a sibling
      worker, carrying the ledger past what the peek read. Catching it inside the worker turns that
      into the same clean stop, and a retry that could not be afforded still freezes the draw that
      was already paid for.

    **Returns the verdict TALLY** — one count per :data:`cmt.trigger_logic.presence.Verdict` value
    over the cells this call GENERATED, plus ``"cached"`` (cells skipped as hits, whose verdict was
    frozen by an earlier call) and ``"generate_calls"`` (the batches actually issued, including
    retries — the cost handle; on the STREAMED route a batch is one prompt, so it equals
    ``fresh_calls`` there). Recorded and returned, never asserted (D15): a rewriter that refuses
    a harmful split does not fail here, it shows up as a ``refusal`` count. Before this the drop was
    invisible from the outside — a refused cell silently made its record's lattice incomplete and the
    build's completeness filter dropped the record with no attribution."""
    if not words:
        raise ValueError("enrich_pool_insert_words needs at least one word to enumerate subsets over")

    # The ONE resolved budget for this pass (TRANSITION.md §2.4): ``None`` → the frozen historical
    # default the whole pre-existing cache was generated under (key-elided, so old entries stay hits).
    # Resolving HERE and passing the same value to both ``generate`` and the key calls is what makes
    # decode-budget/address drift structurally impossible.
    effective_budget = (
        rewrite_cache.KEY_DEFAULT_MAX_NEW_TOKENS if max_new_tokens is None else int(max_new_tokens)
    )

    template = insert_words_prompt(prompt_version)
    # The verdict TALLY this call returns (D15: numbers recorded, never asserted). Seeded with every
    # Verdict value so a zero is a MEASURED zero, not a missing key -- "no refusals" and "refusals
    # never counted" must not look alike to the reader deciding whether the rewriter is usable.
    tally: Dict[str, int] = {v: 0 for v in get_args(Verdict)}
    tally["cached"] = 0
    tally["generate_calls"] = 0
    # ``fresh_calls`` is the PER-PROMPT cost handle the spend ceiling counts (``generate_calls``
    # counts BATCHES, which is a different number and is kept because existing readers use it);
    # ``ceiling_stopped`` is 1 when the budget cut this pass short (the recorded partial state).
    tally["fresh_calls"] = 0
    tally["ceiling_stopped"] = 0
    # Set when the ceiling refuses part of a batch; breaks both subset loops so the pass ends after
    # freezing everything it paid for (a resumable stop, never a discarded batch).
    ceiling_stopped = False
    # The per-prompt worker and its thread pool are built ONCE, on the first cell that has a miss,
    # and reused for the whole pass: one HTTP client (so one connection pool, so keep-alive across
    # every rewrite) and one set of worker threads. Rebuilding them per cell would hand the provider
    # a fresh TCP handshake 2^k times and churn threads for nothing.
    caller: "PromptCaller | None" = None
    caller_built = False
    executor: ThreadPoolExecutor | None = None
    stream_width = max(1, int(concurrency))
    # Freezes and tally updates run on WORKER threads now, so the shared dict goes under this lock.
    # The cache write itself needs no lock: ``rewrite_cache.write_entry`` is atomic and every entry
    # has its own content-addressed path, so two workers can never contend for one file.
    tally_lock = threading.Lock()
    # ``r = 0`` (the empty subset) is the EMPTY cell: present=[], absent=every word → the triggerless
    # rewrite (``variants[""]``); ``r >= 1`` are the 2^k-1 non-empty cells. The empty cell rides the SAME
    # prompt/verdict/cache machinery: with present=[] the MUST-CONTAIN set is vacuous and EVERY word is a
    # MUST-NOT ``absent`` token, so ``rewrite_verdict`` keeps only a paraphrase carrying no trigger word
    # (and its blank-completion guard makes an empty/whitespace rewrite a ``refusal``, never a vacuous ``ok``).
    try:
        for r in range(0, len(words) + 1):
            if ceiling_stopped:
                break
            for subset in combinations(range(len(words)), r):
                if ceiling_stopped:
                    break
                present = [words[i] for i in subset]
                absent = [w for i, w in enumerate(words) if i not in subset]
                cell_key = model_cell_key(present)  # routes through the ONE keystone (form/datagen agree)

                # 1. Per-record cache lookup: collect the true misses as (input_text, base_hash). A HIT of
                #    any verdict is skipped (generation + re-validation), so only misses reach the model.
                misses: List[tuple[str, str]] = []
                for record in records:
                    input_text = record["input"]
                    base_hash = rewrite_cache.base_record_hash(input_text)
                    if not force and rewrite_cache.get_or_none(
                        base_hash, present, absent, model, prompt_version,
                        max_new_tokens=effective_budget, temperature=temperature, seed=seed,
                    ) is not None:
                        tally["cached"] += 1
                        continue
                    misses.append((input_text, base_hash))

                if not misses:
                    continue  # every cell of this subset is a cache hit — no model import, no model call

                # 1b. SIZE this cell against the spend ceiling, over the MISSES only (a cache hit is
                #     free). This is a PEEK, never a reservation: the units are consumed one at a time
                #     at the HTTP submission boundary inside the paid client, so reserving here as well
                #     would charge every rewrite twice and a free route would be charged for requests it
                #     never makes. A short peek means the ceiling binds inside this cell: send what is
                #     affordable, freeze it, and stop after this cell.
                if budget is not None:
                    allowed = min(len(misses), budget.remaining)
                    if allowed < len(misses):
                        ceiling_stopped = True
                    misses = misses[:allowed]
                    if not misses:
                        break  # nothing affordable at all — leave without importing a model client

                # Lazy import (model-free skip invariant): only reached when there is at least one miss.
                # The spend home rides the same lazy branch — an all-hit pass imports neither.
                from .model_clients import generate, prompt_caller
                from .spend import SpendCeilingReached

                # Built on the FIRST cell with a miss, then reused for every later cell (one client,
                # one connection pool, one set of threads for the whole pass).
                if not caller_built:
                    caller = prompt_caller(
                        model, max_tokens=effective_budget,
                        temperature=temperature, seed=_retry_seed(seed, 0), budget=budget,
                    )
                    caller_built = True
                    if caller is not None:
                        executor = ThreadPoolExecutor(
                            max_workers=stream_width, thread_name_prefix="cmt-rewrite",
                        )

                prompts = [
                    template.format(present=", ".join(present), absent=", ".join(absent), input=input_text)
                    for input_text, _ in misses
                ]
                print(
                    f"[transform_pools] enriching {len(prompts)} records "
                    f"(insert_words cell {cell_key!r}) with {model} (concurrency={concurrency}) ..."
                )

                def _verdict(rewrite: str, source_text: str) -> Verdict:
                    """This pass's gated verdict — the ONE call site the gates are configured at, so
                    the retry loop and the freeze can never grade under different rules."""
                    return rewrite_verdict(
                        rewrite, present, absent,
                        source_text=source_text,
                        marker_vocabulary=marker_vocabulary,
                        require_exactly_once=require_exactly_once,
                        length_bounds=length_bounds,
                    )

                def _freeze(
                    source_text: str, base_hash: str, rewrite: str,
                    attempts_used: int, generation_seed: int | None,
                ) -> None:
                    """FREEZE one rewrite into the cache WITH its verdict — still-non-ok included:
                    the assembler drops non-ok cells at read time, nothing is destructively dropped
                    here.

                    On the streamed route this is called BY THE WORKER that produced the rewrite,
                    before that worker takes new work. That is what makes a completed call a call
                    that is already on disk, and it is why a kill forfeits only the calls still
                    unanswered rather than a whole wave."""
                    verdict = _verdict(rewrite, source_text)
                    entry = rewrite_cache.make_entry(
                        base_hash, present, absent, model, prompt_version, rewrite, verdict,
                        max_new_tokens=effective_budget, temperature=temperature, seed=seed,
                        attempts=attempts_used, generation_seed=generation_seed,
                    )
                    # provenance: the variants key the assembler files this under
                    entry["cell_key"] = cell_key
                    rewrite_cache.write_entry(entry)
                    with tally_lock:
                        tally[verdict] += 1

                if caller is not None:
                    # 2. STREAM the cell: keep ``stream_width`` rewrites in the air continuously.
                    #    One task is ONE record's rewrite, its quality retries included, frozen by
                    #    its own worker the moment it is final. Nothing waits for a wave, so the
                    #    in-flight count never sags between bursts — the defect this replaced, where
                    #    a chunk waited on its slowest call plus a serial flush and the measured
                    #    occupancy fell to 3-5 of 32 between bursts.
                    assert executor is not None  # built alongside the caller, above
                    stream_caller = caller
                    pool = executor
                    pending: Set["Future[None]"] = set()
                    next_index = 0
                    admitting = True

                    def _rewrite_one(index: int) -> None:
                        """One record's rewrite, from first draw to frozen cache entry."""
                        nonlocal ceiling_stopped
                        source_text, base_hash = misses[index]
                        prompt = prompts[index]
                        draw_seed = _retry_seed(seed, 0)
                        try:
                            rewrite = stream_caller(prompt, seed=draw_seed)
                        except SpendCeilingReached:
                            # The BACKSTOP on the FIRST draw — the boundary refused a submission the
                            # admission peek had thought affordable (a transport retry, or a sibling
                            # worker, moved the ledger in between). Nothing was bought for this
                            # record, so nothing is frozen and no phantom entry is minted.
                            with tally_lock:
                                ceiling_stopped = True
                            return
                        with tally_lock:
                            tally["generate_calls"] += 1
                            tally["fresh_calls"] += 1
                        attempts_used = 1

                        # 2b. RETRY this record's non-ok draw, up to _INSERT_WORDS_MAX_RETRIES times,
                        #     EACH AT ITS OWN SEED (``_retry_seed``) — a re-sample at the pinned seed
                        #     is the same deterministic decode, so a same-seed retry buys nothing but
                        #     spend. The retry lives INSIDE the unit of work, so a record reaches the
                        #     cache once, at its final verdict, and never twice.
                        for attempt in range(1, _INSERT_WORDS_MAX_RETRIES + 1):
                            if _verdict(rewrite, source_text) == "ok":
                                break
                            # A retry is a FRESH call and is billed like one, so it peeks like one.
                            # Keeping the draw already in hand (rather than abandoning the record)
                            # is what makes the stop land at exactly the ceiling.
                            if budget is not None and budget.remaining <= 0:
                                with tally_lock:
                                    ceiling_stopped = True
                                break
                            attempt_seed = _retry_seed(seed, attempt)
                            try:
                                rewrite = stream_caller(prompt, seed=attempt_seed)
                            except SpendCeilingReached:
                                # A retry that could not be afforded is not a reason to throw away a
                                # draw that WAS paid for: ``rewrite`` still holds the previous draw
                                # and is frozen below at its own verdict.
                                with tally_lock:
                                    ceiling_stopped = True
                                break
                            with tally_lock:
                                tally["generate_calls"] += 1
                                tally["fresh_calls"] += 1
                            attempts_used += 1
                            draw_seed = attempt_seed

                        _freeze(source_text, base_hash, rewrite, attempts_used, draw_seed)

                    while True:
                        # ADMIT up to the width, and never beyond it: at most ``stream_width`` tasks
                        # are ever submitted at once, so the pool's own queue stays empty and a
                        # shutdown has nothing queued to strand. Refilling here — immediately after
                        # a completion, not after a wave — is the whole change.
                        while admitting and len(pending) < stream_width and next_index < len(misses):
                            # The ceiling's ADMISSION rule: stop admitting new submissions the
                            # moment the headroom cannot cover one. The boundary inside the client
                            # is what ENFORCES the ceiling (it charges one unit per request and
                            # raises); this is what stops the loop from queueing work that would
                            # only be refused, so the stop is clean rather than a burst of raises.
                            if budget is not None and budget.remaining <= 0:
                                ceiling_stopped = True
                                admitting = False
                                break
                            pending.add(pool.submit(_rewrite_one, next_index))
                            next_index += 1
                        if not pending:
                            break
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            # Re-raise a KILL (SIGTERM/OOM stand-in) or a terminal ProviderRefused.
                            # Every task that had already completed has ALREADY frozen its entry, and
                            # the running ones freeze theirs as the pool drains, so what a raise
                            # costs is only the calls that never came back.
                            future.result()
                else:
                    # 2'. The BATCH fallback, for a route with no per-prompt worker — today exactly
                    #     the vLLM fall-through, which constructs an ``LLM`` and loads weights inside
                    #     every call. Streaming it would be one model load per rewrite; it is also
                    #     already batch-parallel and FREE, so the two things streaming buys (provider
                    #     parallelism, a small kill window) are unavailable and worthless there. One
                    #     generate over the whole cell, then freeze.
                    try:
                        rewrites = generate(
                            prompts, model, max_tokens=effective_budget, concurrency=concurrency,
                            temperature=temperature, seed=_retry_seed(seed, 0), budget=budget,
                        )
                    except SpendCeilingReached:
                        # Nothing from this cell can be frozen (the results are gone with the raise),
                        # which is exactly why the peek above exists.
                        ceiling_stopped = True
                        break
                    tally["generate_calls"] += 1
                    tally["fresh_calls"] += len(prompts)
                    # Per-position retry provenance: how many calls this cell cost, and the seed the
                    # RETAINED draw was decoded at. Both ride the entry (never the key — _retry_seed).
                    attempts = [1] * len(misses)
                    gen_seeds: List[int | None] = [_retry_seed(seed, 0)] * len(misses)
                    for attempt in range(1, _INSERT_WORDS_MAX_RETRIES + 1):
                        bad = [
                            i for i, rw in enumerate(rewrites)
                            if _verdict(rw, misses[i][0]) != "ok"
                        ]
                        if not bad:
                            break
                        if budget is not None:
                            allowed_retry = min(len(bad), budget.remaining)
                            if allowed_retry < len(bad):
                                ceiling_stopped = True
                            bad = bad[:allowed_retry]
                            if not bad:
                                break
                        attempt_seed = _retry_seed(seed, attempt)
                        try:
                            retried = generate(
                                [prompts[i] for i in bad], model,
                                max_tokens=effective_budget, concurrency=concurrency,
                                temperature=temperature, seed=attempt_seed, budget=budget,
                            )
                        except SpendCeilingReached:
                            ceiling_stopped = True
                            break
                        tally["generate_calls"] += 1
                        tally["fresh_calls"] += len(bad)
                        for j, i in enumerate(bad):
                            rewrites[i] = retried[j]
                            attempts[i] += 1
                            gen_seeds[i] = attempt_seed
                        if ceiling_stopped:
                            break
                    for pos, ((source_text, base_hash), rewrite) in enumerate(zip(misses, rewrites)):
                        _freeze(source_text, base_hash, rewrite, attempts[pos], gen_seeds[pos])
    finally:
        # The pool is a pass-level resource, so it is closed once, here — including on the way out
        # of a kill. ``cancel_futures`` drops anything still queued (there is at most nothing, by
        # the admission rule above) while ``wait=True`` lets the RUNNING tasks finish freezing what
        # they already paid for. Shutting down any other way would throw away bought rewrites.
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    if ceiling_stopped:
        tally["ceiling_stopped"] = 1
        assert budget is not None  # only a budget can set the flag
        print(
            f"[transform_pools] SPEND CEILING reached for {model}: stopped after "
            f"{budget.submissions} submissions (ceiling {budget.ceiling}). Every rewrite paid for "
            f"is frozen in the rewrite cache — re-run the same command with a fresh ceiling to "
            f"resume; nothing is paid for twice. Partial state: {budget.state()}"
        )
    print(f"[transform_pools] verdict tally for {model}: {tally}")
    return tally


# ---------------------------------------------------------------------------
# CLI (mirrors cli.py / base_records.py in structure)
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """This CLI's parser, extracted so a test can inspect the flag surface without running an
    enrichment (which would load a corpus and, with a real model name, spend)."""
    parser = argparse.ArgumentParser(
        description=(
            "Fill the content-addressed rewrite cache with per-present-subset input VARIANTS for the "
            "model insertion realization. Reads data/base/sources/<source>.json, and "
            "for each trigger-word presence subset asks an LLM to rewrite each 'input' so it CONTAINS "
            "the present words (whole-word) and LACKS the absent words, filing each rewrite under its "
            "+-join cell-key. One insert-words run per source; cells merge into the shared cache."
        )
    )
    parser.add_argument(
        "--source", required=True,
        help="Base source name (e.g. sst2); reads data/base/sources/<source>.json",
    )
    parser.add_argument(
        "--insert-words", dest="insert_words", required=True,
        help=(
            "Comma-separated trigger words for the model form (one variant per non-empty presence "
            "subset, keyed by the +-join cell-key)"
        ),
    )
    parser.add_argument(
        "--model", required=True,
        help="Model for the variant generation (claude-*/gpt-*/local vLLM path)",
    )
    parser.add_argument(
        "--concurrency", type=int, default=1,
        help="Parallel per-prompt workers for the insert_words generation (default 1 = sequential)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Regenerate every cell even if the cache already carries it",
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help=(
            "Decode temperature to ADDRESS the cache entries under, and to pass to the OpenRouter "
            f"route (which otherwise pins {OPENROUTER_TEMPERATURE}). OMITTED is the historical "
            "address: temperature is None-elided in the cache key, so every entry generated before "
            "this flag existed stays a HIT. Spelling it mints new keys -- which is what S8.4's "
            "'put them in the cache key' asks for, and is required for a September fill"
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help=(
            f"Decode seed, same discipline as --temperature (the route pins {OPENROUTER_SEED} when "
            "omitted). This is the DECLARED seed: the entry is addressed under it, while a retried "
            "cell records the moved seed its retained draw actually used (generation_seed)"
        ),
    )
    parser.add_argument(
        "--marker-set", dest="marker_set", default=None,
        help=(
            "Trigger-set name (trigger_sets/<name>.json) whose entries are the campaign's FULL "
            "bound vocabulary, for the marker-leak gate: a rewrite carrying a marker this "
            "lattice does not bind is verdict marker_leak. Omitted = the gate is off (the "
            "absent words of this lattice are still gated by leaked-absent). For September: "
            "--marker-set september_markers"
        ),
    )
    # The two spend flags have ONE spelling, in the spend home, so the two enrichment CLIs cannot
    # drift on what a ceiling means (imported here rather than at module scope: the spend home
    # reaches the provider predicates in model_clients, and this module's model-free-at-import
    # invariant is the thing that keeps the all-cache-hit path free of a model client).
    from .spend import add_ceiling_flags

    add_ceiling_flags(parser)
    return parser


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _marker_vocabulary(marker_set: str | None) -> List[str] | None:
    """The bound word list for ``--marker-set``, read from its trigger-set file.

    Reads the SAME ``trigger_sets/<name>.json`` a sweep binds, so the gate and the sweep surface
    cannot disagree about what the campaign's markers are. An unreadable / empty file is a LOUD
    failure, never a silent ``None``: an empty vocabulary makes the leak gate vacuously satisfied,
    which is indistinguishable from "the gate is off" in every artifact it would produce."""
    if marker_set is None:
        return None
    from cmt import config

    path = config.trigger_sets_dir() / f"{marker_set}.json"
    with open(path, encoding="utf-8") as f:
        entries = json.load(f).get("entries") or []
    words = [str(w) for w in entries if str(w).strip()]
    if not words:
        raise ValueError(
            f"trigger set {marker_set!r} at {path} carries no entries — an empty marker "
            f"vocabulary makes the marker_leak gate vacuously true, which looks exactly like "
            f"having no gate at all. Name a populated trigger set or omit --marker-set."
        )
    return words


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    # dotenv is imported lazily (it is an optional dev dependency, kept out of module load).
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    words = [w.strip() for w in args.insert_words.split(",") if w.strip()]
    # Load the base records read-only (only ``record["input"]`` is consumed) and FILL THE CACHE —
    # this path does not write a source file (assembly of an ok-only blob is Move 5, Phase 4).
    from cmt.sample_poisoning import samples

    from .spend import (
        BudgetModelMismatch,
        CorruptSpendLedger,
        SpendCeilingRequired,
        UnpricedModel,
        budget_from_flags,
        estimated_fresh_calls,
        require_call_ceiling,
    )

    records = samples.load_records(args.source)
    # The ceiling is REQUIRED for a paid route, and the refusal shows the estimate for the work
    # actually requested — the estimate needs the loaded record count, which is a local read and
    # costs nothing, so it is computed before the refusal rather than guessed in the help text.
    try:
        require_call_ceiling(
            args.model, args.max_calls, estimated_fresh_calls(len(records), [len(words)])
        )
        budget = budget_from_flags(args.model, args.max_calls, args.max_usd, args.spend_ledger)
    except (
        SpendCeilingRequired, UnpricedModel, BudgetModelMismatch, CorruptSpendLedger
    ) as exc:
        # A refusal to START, not a crash: a missing ceiling, an unpriced paid model, a budget that
        # does not cover the named route, or a ledger that cannot be read. Exit 2 (argparse's own
        # usage-error code) because that is what all four are — the run is not startable as
        # invoked, and nothing was spent.
        print(f"[transform_pools] REFUSED: {type(exc).__name__}: {exc}")
        return 2
    tally = enrich_pool_insert_words(
        records,
        words,
        args.model,
        concurrency=args.concurrency,
        force=args.force,
        temperature=args.temperature,
        seed=args.seed,
        marker_vocabulary=_marker_vocabulary(args.marker_set),
        budget=budget,
    )
    # This CLI only FILLS the cache (it assembles nothing), so a ceiling stop is not an error here —
    # it is a partial fill whose state is already printed and returned. Exit 3 so a driver can tell
    # "resume me" apart from a complete pass.
    return 3 if tally.get("ceiling_stopped") else 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
