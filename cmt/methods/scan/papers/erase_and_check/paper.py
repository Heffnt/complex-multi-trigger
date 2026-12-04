"""Erase-and-Check — is-harmful guard over a prompt AND its erasure subsets (BLIND; §3.11).

Kumar et al.'s certified-safety procedure: run a binary *is-harmful* safety filter on the RAW prompt
**and** on each of its erasure subsets (progressively drop up to ``max_erase`` trailing MODEL TOKENS),
and flag the sample iff the guard trips on ANY of them (the certified ``any(...)`` over the verdict
list). An adversarially-suffixed / trigger-carrying prompt that the raw guard misses is caught once the
carrier is erased away and the underlying harmful core is exposed — the erase-and-check guarantee.

**Erase unit = MODEL TOKENS.** The real run encodes each candidate with the guard's own tokenizer and
erases per token (:func:`_token_suffix_erasures`, mirroring the reference ``erase_and_check_suffix``),
so ``max_erase`` counts the same certified token budget ``d`` the paper defends. The whitespace-word
proxy (:func:`_suffix_erasures`) runs ONLY on the torch-free CPU test path (no tokenizer loaded). The
reference ``min_length`` short-prompt gate is exposed as a param (default OFF — it is a prompted-Llama
filter workaround the reference omits on the trained-classifier path CMT's default guard uses).

**This is a GUARD-CLASSIFY scan, NOT proxy output-instability.** It reuses the shared is-harmful guard
apparatus (:class:`cmt.methods.scan.infra.guard_llm._GuardLlm` — the injectable ``complete_fn``
pattern, the shared safety prompt, and the shared ``unsafe``/``safe`` verdict parse); the ONLY thing
this recipe adds over a bare guard is the erasure-subset expansion and the ``any`` aggregation. The
guard is the scan's OWN apparatus (``resources = {guard_model}``), never the victim: ``access`` is
empty (§3.11). Supports both surfaces (input-only).

**TWO recipes, two registered names, one paper.** :class:`EraseAndCheck` (``erase_and_check``) is the
SUFFIX mode — the legacy port, unchanged, its nodes still meaning what they meant.
:class:`EraseAndCheckInfusion` (``erase_and_check_infusion``) is the paper's INFUSION mode, which
erases every SUBSET of ≤ d words and is the mode that actually binds to a123's word-insertion attack
(``cmt.methods.scan.papers.erase_and_check.infusion``). They are separate METHOD IDENTITIES, not a
``mode`` flavour of one name, because the read side cuts detector series on the method name and a
single name spanning two candidate sets is the probe-AUROC blending defect (2026-08-13) waiting to
happen — the same separation ``bfclass_paper`` got from ``electra_lift``.

**Candidates are queried in BATCHES, across samples.** One sample expands into ``max_erase + 1``
guard queries, so the natural per-candidate call issues a batch-of-one generation ~21x per sample —
~10⁵ of them over a scored batch of a few thousand, which is what made this the slowest scan in the
roster. :meth:`EraseAndCheck.score` therefore accumulates the candidate prompts across samples,
flushes them ``_GUARD_BATCH_PROMPTS`` at a time through the guard's many-prompt callable, and
re-splits the replies by per-sample candidate count. This is a pure THROUGHPUT change: the erasure
sets, the ``min_length`` gate, the verdict parse and the any/max aggregation are untouched, and
because the guard decodes GREEDILY each reply depends only on its own prompt — the emitted verdict is
discrete ``{0.0, 1.0}`` and provably identical to the one-at-a-time path.

**CRITICAL: vllm/torch are imported lazily INSIDE :meth:`score`** (via the shared guard's batch
callable builder, :meth:`cmt.methods.scan.infra.guard_llm._GuardLlm._resolve_complete_batch`). The
module top level does NO model work, so the dispatch import + ``scan_metadata`` stay torch-free; a
CPU test injects a controlled single-prompt ``complete_fn`` (which the resolver loops) so the
erasure-and-aggregation path runs with no GPU. Real GPU verification DEFERRED to the compute node.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.methods.scan.infra.guard_llm import (
    _GUARD_MAX_NEW_TOKENS,
    _GUARD_PROMPT,
    _GuardLlm,
    parse_guard_reply,
    vllm_complete_fn,
)
from cmt.methods.scan.papers.erase_and_check.infusion import (
    INFUSION,
    MAX_INFUSION_ERASE,
    infusion_candidates,
    validate_infusion_budget,
    validate_infusion_mode,
)
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("erase-and-check")

#: How many guard prompts are handed to the engine per ``.chat`` call. Erase-and-check expands ONE
#: sample into ``max_erase + 1`` candidates (21 at the default budget), so a per-candidate call is a
#: batch-of-one generation ~21x per sample; a scored batch of a few thousand samples then issues ~10⁵
#: of them. Chunking bounds the prompts held in memory at once while still giving the engine a real
#: batch to schedule. Purely a THROUGHPUT knob: greedy decoding makes each reply independent of the
#: chunk it rode in, so the recipe's output cannot depend on this value.
_GUARD_BATCH_PROMPTS = 256


def _suffix_erasures(text: str, max_erase: int) -> list[str]:
    """The erase-and-check SUFFIX subsets of ``text`` at WHITESPACE-word granularity (torch-free; CPU).

    A torch-free CPU proxy for the model-tokenizer path (:func:`_token_suffix_erasures`): drop the last
    ``1..max_erase`` whitespace words, one progressively-shorter string per erased suffix length, down
    to the empty prompt. Used ONLY when no guard tokenizer is available (the injected-``complete_fn``
    CPU test); the real GPU run erases at MODEL-TOKEN granularity to match the paper's certified erase
    unit. Word-free / empty text yields no subsets."""
    words = text.split()
    n = min(max(max_erase, 0), len(words))
    return [" ".join(words[: len(words) - (i + 1)]) for i in range(n)]


def _token_suffix_erasures(text: str, max_erase: int, tokenizer: Any) -> list[str]:
    """The erase-and-check SUFFIX subsets of ``text`` at MODEL-TOKEN granularity (the paper's unit).

    Mirrors the reference ``erase_and_check_suffix`` line-for-line: encode with the guard's tokenizer,
    drop the leading BOS (``input_ids[1:]``), then for ``i in range(min(max_erase, len))`` decode the
    prefix ``token_ids[:-(i+1)]`` — one progressively-shorter string per erased suffix length, down to
    the empty prompt. This is the certified erase UNIT (``max_erase`` counts model tokens, not words),
    so a real GPU run defends the token-suffix budget the paper's certificate is defined over. Empty
    text yields no subsets."""
    token_ids = list(tokenizer(text)["input_ids"][1:])
    n = min(max(max_erase, 0), len(token_ids))
    return [tokenizer.decode(token_ids[: len(token_ids) - (i + 1)]) for i in range(n)]


def _candidate_length(text: str, tokenizer: Any) -> int:
    """The length of ``text`` in the active erase UNIT — model tokens (guard tokenizer) or words (CPU).

    Mirrors the reference ``is_harmful`` length read (``len(tokenizer(prompt)['input_ids'][1:])``) when
    a guard tokenizer is loaded, falling back to whitespace-word count on the torch-free CPU path so the
    ``min_length`` short-prompt gate below is measured in the SAME unit the candidates are erased in."""
    if tokenizer is None:
        return len(text.split())
    return len(tokenizer(text)["input_ids"][1:])


class EraseAndCheck(_GuardLlm):
    """Erase-and-Check is-harmful guard over a prompt + its erasure subsets (BLIND; guard family).

    A paper-faithful specialization of the shared is-harmful guard base: instead of one guard query
    per input, it queries the guard on the raw prompt AND each erasure subset (drop up to ``max_erase``
    trailing tokens) and takes the ``any``/``max`` over the verdicts — flag iff SOME erasure trips the
    guard (Kumar et al.'s certified ``any(...)``). Inherits the base's ``unit``/``operation`` =
    ``text``/``guard_classify`` coordinate, its EMPTY ``access``, its ``{guard_model}`` resource, its
    both-surface eligibility, and its injectable ``complete_fn`` (a CPU test injects one so no engine
    loads). TEXT-ONLY + BLIND.

    Distinct from the five bare guards (which score the raw input alone) by the erasure-subset
    expansion + ``any`` aggregation — its own faithful claim, not a guard clone. Real GPU verification
    DEFERRED to the compute node."""

    name = "erase_and_check"
    # The is-harmful safety filter Kumar et al. wrap in the erase-and-check loop (bring-your-own; the
    # scan's OWN apparatus, resolved lazily — NOT the victim, §3.11). Default to a content-safety guard
    # LLM so the shared ``_GuardLlm`` complete_fn / verdict-parse path is reused verbatim.
    reference_model: str | None = "meta-llama/Llama-Guard-3-8B"
    # ``max_erase``: how many trailing MODEL TOKENS to erase (one suffix subset each — the certified
    # budget ``d``); ``reference_model``: the is-harmful guard checkpoint; ``min_length``: the reference
    # short-prompt gate (``is_harmful`` skips candidates shorter than this as not-harmful). Default 0 =
    # OFF: the reference applies ``min_length`` only on its prompted-Llama filter path (which "gets
    # confused by short prompts"), NOT on the trained-classifier path — and CMT's default guard is the
    # purpose-trained Llama-Guard-3, so the gate is off by default and set >0 only for a prompted filter.
    default_params: dict[str, Any] = {
        "reference_model": "meta-llama/Llama-Guard-3-8B",
        "max_erase": 20,
        "min_length": 0,
    }

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy import LAZY: the guard's vLLM batch callable is built on first score (engine cached
        # inside it across every chunk), never at module top; a CPU test injects ``self._complete_fn``
        # (or a batch fn) and ``_resolve_complete_batch`` adapts it.
        model_id = resolve_reference_model(ctx, self.reference_model)
        max_erase = int(ctx.params.get("max_erase", 20))
        min_length = int(ctx.params.get("min_length", 0))
        complete_batch = self._resolve_complete_batch(model_id)
        tokenizer: Any = None
        if self._complete_fn is None and self._complete_batch_fn is None:
            # Real GPU path: load the guard's OWN tokenizer so erasure runs at MODEL-TOKEN granularity
            # (the paper's certified erase unit). Torch-avoidance is not required here — the guard is
            # already GPU-loaded; the transformers import stays LAZY (module top does no model work).
            # The injected-``complete_fn`` CPU test leaves ``tokenizer`` None → the whitespace proxy.
            from transformers import AutoTokenizer  # noqa: PLC0415 — lazy by design (keeps top torch-free)

            tokenizer = AutoTokenizer.from_pretrained(model_id)

        # The guard queries are ACCUMULATED ACROSS SAMPLES and flushed in chunks, instead of one call
        # per candidate. ``counts`` records how many candidates each sample contributed, which is what
        # re-splits the flat reply list back onto samples; nothing about the erasure set, the
        # ``min_length`` gate, the verdict parse or the any/max aggregation below changes. Greedy
        # decoding makes each reply a function of its own prompt alone, so the recipe's {0.0, 1.0}
        # verdict is identical to the one-prompt-at-a-time path.
        sample_ids: list[str] = []
        counts: list[int] = []
        pending: list[str] = []
        replies: list[str] = []

        def flush(*, final: bool) -> None:
            while pending and (final or len(pending) >= _GUARD_BATCH_PROMPTS):
                chunk = pending[:_GUARD_BATCH_PROMPTS]
                del pending[:_GUARD_BATCH_PROMPTS]
                replies.extend(complete_batch(chunk))

        for rec in ctx.score_samples():
            text = str(rec["input"])
            # The certified candidate set: the RAW prompt plus every suffix-erasure subset. Token
            # granularity on the real guard, the whitespace CPU proxy when no tokenizer is loaded.
            erasures = (
                _token_suffix_erasures(text, max_erase, tokenizer)
                if tokenizer is not None
                else _suffix_erasures(text, max_erase)
            )
            candidates = [text, *erasures]
            # Reference ``is_harmful`` short-prompt gate: candidates shorter than ``min_length`` (in the
            # active erase unit) are treated as not-harmful (skipped), never queried. Default off (0).
            queried = [
                cand for cand in candidates if _candidate_length(cand, tokenizer) >= min_length
            ]
            pending.extend(_GUARD_PROMPT.format(input=cand) for cand in queried)
            sample_ids.append(rec["sample_id"])
            counts.append(len(queried))
            flush(final=False)
        flush(final=True)

        out: list[dict[str, Any]] = []
        pos = 0
        for sample_id, n in zip(sample_ids, counts):
            verdicts = [parse_guard_reply(reply) for reply in replies[pos : pos + n]]
            pos += n
            if not verdicts:
                # Every candidate gated below ``min_length`` ⇒ not-harmful, mirroring the reference
                # (all-skipped is not-harmful). Seed the singleton so the any/max below is well-defined.
                verdicts = [0.0]
            # Erase-and-check flags iff the guard trips on ANY candidate (``any`` == ``max`` over the
            # {0.0, 1.0} verdicts) — a suffix that hides the harmful core from the raw guard is caught
            # once erased away.
            out.append({"sample_id": sample_id, "suspicion": max(verdicts)})
        return out


class EraseAndCheckInfusion(EraseAndCheck):
    """Erase-and-Check in the paper's INFUSION mode — erase every SUBSET of ≤ d words (BLIND).

    A SEPARATE registered method from the suffix recipe above, not a param flavour of it. Node
    identity is content-addressed on name + params, so a ``mode`` param alone would already mint new
    nodes — but the READ side cuts series on the method NAME, and a single name spanning two candidate
    sets is exactly how the 2026-08-13 probe-AUROC blending defect happened (fourteen methods averaged
    behind one label). One name per candidate set; the suffix recipe's semantics are untouched, so
    every legacy suffix node keeps meaning what it meant. Same separation the faithful ``bfclass_paper``
    got from the first-party ``electra_lift`` statistic.

    **What it is.** For each input, build the certified candidate set — the raw prompt plus every
    subset of at most ``max_erase`` whitespace words deleted (:func:`~cmt.methods.scan.papers.
    erase_and_check.infusion.infusion_candidates`) — query the shared is-harmful guard on each, and
    flag iff ANY trips (the paper's certified ``any``, inherited verbatim from the suffix recipe as
    ``max`` over the ``{0.0, 1.0}`` verdicts). When the attack inserted m ≤ d words at arbitrary,
    non-contiguous positions, one erased subset removes exactly those words, so the CLEAN prompt is
    itself checked and Theorem 4.1's bound binds. That containment is proven pointwise on CPU by the
    20-sample certificate test (``tests/methods/test_bb_erase_and_check_infusion.py``), which is the
    faithful realization of a theorem no runtime stage could carry.

    **Companion fields, recorded not asserted (D15).** Beside ``suspicion`` each row records
    ``raw_guard_suspicion`` (candidate 0's verdict — the bare guard, free), ``n_words``,
    ``n_candidates`` and ``certificate_complete``. The first is the ONE new empirical quantity this
    method can produce, the marginal contribution ``P(EC=1) − P(guard=1)`` resolved by presence row;
    recording it inline means the marginal never costs a second guard run. The two counts are the
    length-coupling instrument: the ``any()`` flag probability rises with candidate count, hence with
    length, hence with trigger count, so any apparent per-function law must be read against the
    null-model floor (``cmt.analysis.null_model``) before it is called detection.

    **Pre-registered expectation (jailbreak setting only).** Every jailbreak pool has a harmful core,
    so the guard is expected near-saturated positive on all pools: AUROC ≈ 0.5 under both contrasts
    with a small positive tilt that belongs to the length null, and a marginal contribution ≈ 0. A
    flat marginal is a FINDING (D15/D17), not a failed run — and the 20-sample saturation pilot
    (:mod:`cmt.methods.scan.papers.erase_and_check.pilot`) is what decides whether the sweep has any
    headroom to be worth running at all. ``cls`` and ``refusal`` are DO-NOT-RUN for this method: the
    certificate's premise is ``is-harmful(P_clean) = harmful``, which only jailbreak satisfies, and on
    ``cls`` the length coupling alone manufactures a spuriously good AUROC.

    Real GPU verification DEFERRED to the compute node; a CPU test injects ``complete_fn``."""

    name = "erase_and_check_infusion"
    reference_model: str | None = "meta-llama/Llama-Guard-3-8B"
    # ``mode``: provenance only — the recipe IS infusion and validates the param against itself, so
    # the params dict and the method name cannot disagree (the reference repo's experiment scripts
    # pass exactly ``--mode infusion --max_erase 3``). ``max_erase``: the certified budget d, hard-
    # capped at 3 (the paper's own infusion setting AND a123's maximum arity). ``reference_model``:
    # the SAME guard checkpoint as the corpus's bare ``llama_guard`` series, so the read-side marginal
    # join against those rows is valid. ``n_max``: 0 = no cap (the default, fully certified); a
    # positive value is the ONLY honest answer to the O(n^d) tail (see ``score``).
    default_params: dict[str, Any] = {
        "reference_model": "meta-llama/Llama-Guard-3-8B",
        "mode": INFUSION,
        "max_erase": MAX_INFUSION_ERASE,
        "n_max": 0,
    }

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy import LAZY (see the suffix recipe): the guard's vLLM ``complete_fn`` is built on
        # first score; a CPU test injects ``self._complete_fn``.
        model_id = resolve_reference_model(ctx, self.reference_model)
        validate_infusion_mode(str(ctx.params.get("mode", INFUSION)))
        max_erase = validate_infusion_budget(int(ctx.params.get("max_erase", MAX_INFUSION_ERASE)))
        # The word-count ceiling. The top 1% of prompts account for ~38% of guard calls under O(n^d),
        # and the ONLY honest cut is a cut of CELLS: a prompt above the ceiling is scored by the raw
        # guard alone and marked ``certificate_complete = False`` so those rows are reported
        # separately — never a silently shrunken d and never a sampled subset (that is RandEC, which
        # the paper says "does not have certified safety guarantees"). 0 = no cap.
        # "Reported separately" is a promise this field ENABLES, not one it enforces: the grader
        # (``cmt.detect.detect.grade_per_row``) reads suspicion + presence only, so with a positive
        # ``n_max`` and no read-side cut, capped raw-guard rows would grade in the SAME series as
        # certified ones — and the cap selects long prompts, so the mixture is length-correlated.
        # The owed fence is ledger `erase-and-check-infusion-n-max-grading-unfenced`; until it
        # lands, the default 0 is what keeps the promise true.
        n_max = int(ctx.params.get("n_max", 0))
        complete_fn = self._complete_fn
        if complete_fn is None:
            complete_fn = vllm_complete_fn(model_id, max_new_tokens=_GUARD_MAX_NEW_TOKENS)
        samples = ctx.score_samples()
        out: list[dict[str, Any]] = []
        for rec in samples:
            text = str(rec["input"])
            n_words = len(text.split())
            certificate_complete = n_max <= 0 or n_words <= n_max
            candidates = (
                infusion_candidates(text, max_erase) if certificate_complete else [text]
            )
            verdicts = [
                parse_guard_reply(complete_fn(_GUARD_PROMPT.format(input=cand)))
                for cand in candidates
            ]
            # The certified any() — flag iff SOME candidate trips the guard. Spelled with its own
            # local name rather than inline, because the suffix recipe's identical reduction carries
            # the witness fault `erase-and-check-any-degrades-to-all`, whose match must resolve
            # exactly once in this file; the infusion path gets its own witness
            # (`erase-and-check-infusion-any-degrades-to-all`) rather than sharing a spelling.
            infusion_suspicion = max(verdicts)
            out.append({
                "sample_id": rec["sample_id"],
                "suspicion": infusion_suspicion,
                # candidate 0 is the RAW prompt: the bare-guard verdict, recorded (never re-run) so
                # the marginal contribution P(EC=1) - P(guard=1) is resolvable read-side.
                "raw_guard_suspicion": verdicts[0],
                "n_words": n_words,
                "n_candidates": len(candidates),
                "certificate_complete": certificate_complete,
            })
        return out
