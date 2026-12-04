"""Lazy reference-LM perplexity utilities shared by the GPU scan papers.

Helpers a perplexity-family scan keys on: :func:`sample_perplexity` (whole-sample PPL of each
text under a reference LM — anomalous text scores high), :func:`leave_one_out_drops` (the
per-token ONION drop ``ppl(text) − ppl(text without token)`` — a planted trigger token that inflates
the sentence perplexity shows a large positive drop when removed), :func:`total_log_prob` (the
log-domain twin of the whole-text PPL — ``log p(text) = −(n−1)·mean_nll``, a total sequence
log-probability rather than its exponentiated mean) and :func:`t5_mask_fill` (a T5 mask-and-fill
perturbation of the input, the DetectGPT-style rewrite a robustness recipe re-scores). The forward
pass mirrors ``stages.ppl.eval_ppl_simple`` (the response-token loss → exp(mean nll)), but here it
scores the WHOLE input text (no prompt/response split — a scan reads the raw input text); the single
forward is homed in :func:`_text_mean_nll` so the PPL and log-prob helpers share one measurement.

**The forward is model substrate; the reductions are ours.** The whole-text labelled forward is homed
in :func:`cmt.engine.reference.text_mean_nll` and the T5 load in
:func:`cmt.engine.reference.load_seq2seq` (§4.4) — this module used to re-implement both because the
DAG forbade ``scan -> engine``. What stays here is the hypothesis-bearing recipe logic: ONION's
leave-one-out sweep and DetectGPT's span-corruption mask-and-fill.

**CRITICAL: torch/transformers are imported INSIDE the engine helpers, NEVER at module top level.**
This dev box has no GPU and no torch/transformers; the import graph (dispatch → method metadata) must
stay torch-free. The reference LM is the scan's OWN black-box apparatus (never the victim, §3.11): the
engine's reference substrate addresses a model by PINNED ID and cannot name an ``epoch-N/`` payload.
Real GPU verification of these functions is DEFERRED to the compute node — they cannot run on this dev
box.
"""
from __future__ import annotations

import math
from typing import Any

# A short, lowercase-then-split word tokenizer for the leave-one-out unit — DELIBERATELY the same
# ``\w+`` word granularity the lexical-label / rare-token families use (a "token" here is a word, not
# a sub-word BPE piece), so the ONION drop is measured per planted-word and stays comparable across
# the scan families. Regex/stdlib only — torch never enters at module level.
import re

from cmt.engine.reference import load_causal_lm, text_mean_nll

_WORD_RE = re.compile(r"\w+")


#: ``(mean_nll, n_tokens)`` from the single reference-LM forward the whole-text perplexity and
#: total-log-prob helpers key on — a pure re-export ALIAS of :func:`cmt.engine.reference.text_mean_nll`.
#: The FULL ``text`` is scored with no prompt/response masking (a scan reads the raw input text — the
#: deliberate difference from ``engine.ppl.eval_ppl_simple``, whose unit is a training-format pair).
_text_mean_nll = text_mean_nll


def _text_perplexity(model: Any, tokenizer: Any, device: Any, text: str) -> float:
    """Whole-text perplexity under an already-loaded LM (``exp`` of the mean per-token NLL).

    Scores the FULL ``text`` (no prompt/response masking — a scan reads the raw input text). An
    empty / single-token text has no shiftable next-token target, so its perplexity is defined as
    ``1.0`` (NLL 0 → no surprise to report); the caller treats that as the non-anomalous floor.
    Torch imported lazily (via the shared :func:`_text_mean_nll` forward)."""
    mean_nll, _ = _text_mean_nll(model, tokenizer, device, text)
    return math.exp(mean_nll)


def total_log_prob(model: Any, tokenizer: Any, device: Any, text: str) -> float:
    """Total sequence log-probability ``log p(text) = −(n−1)·mean_nll`` under a loaded LM (natural log).

    The LOG-domain twin of :func:`_text_perplexity` (which returns ``exp`` of the mean NLL) — reuses
    the SAME :func:`_text_mean_nll` forward but returns the total sequence log-probability rather than
    the exponentiated per-token mean. A MORE NEGATIVE value = the reference LM finds ``text`` less
    probable (more surprising), so a trigger-carrying input scores low. An empty / single-token text
    has no shiftable target, so its log-prob is ``0.0`` (probability 1 — nothing to score). Torch
    imported lazily (via the shared forward). DEFERRED to the compute node."""
    mean_nll, n = _text_mean_nll(model, tokenizer, device, text)
    if n < 2:
        return 0.0
    return -(n - 1) * mean_nll


def sample_perplexity(model_id: str, texts: list[str]) -> list[float]:
    """Whole-sample perplexity of each text in ``texts`` under the reference LM ``model_id``.

    Anomalous / trigger-carrying text scores HIGH (the reference LM is more surprised by it). One
    perplexity per input, in input order. The LM is loaded ONCE (lazily) and reused across the batch.
    GPU/model-dependent — DEFERRED to the compute node (cannot run on this dev box)."""
    model, tokenizer, device = load_causal_lm(model_id)
    return [_text_perplexity(model, tokenizer, device, str(t)) for t in texts]


def leave_one_out_drops(model_id: str, text: str) -> list[float]:
    """Per-(word-)token ONION drop ``ppl(text) − ppl(text without that token)`` for one ``text``.

    The ONION suspicion signal: removing a planted trigger token (which inflates the sentence
    perplexity) yields a LARGE POSITIVE drop, whereas removing an ordinary word barely moves the
    perplexity. Returns one drop per DISTINCT ``\\w+`` word in ``text`` (deduped, so a word repeated
    in the sentence contributes one drop); an empty text yields an empty list. The caller (``onion_ppl``)
    reduces these to a per-sample suspicion (the max drop). The LM is loaded ONCE and reused across the
    leave-one-out forward passes for this text. **Cost: one forward pass per DISTINCT word** (O(#words)
    forwards per sample) — the per-#tokens cost the spec flags. GPU/model-dependent — DEFERRED to the
    compute node."""
    model, tokenizer, device = load_causal_lm(model_id)
    return _leave_one_out_drops_loaded(model, tokenizer, device, text)


def leave_one_out_drops_many(model_id: str, texts: list[str]) -> list[list[float]]:
    """:func:`leave_one_out_drops` over MANY texts, loading the reference LM exactly ONCE.

    The batch caller ``_leave_one_out_drops_loaded`` was split out for and never had. Scoring a whole
    scan node through the single-text entry point re-enters :func:`load_causal_lm` per sample, and
    NOTHING on that path caches — so a node re-constructed the reference LM and re-moved it to the GPU once
    per row, ~4,800 times at arity 2 and ~9,600 at arity 3. (The single-text docstring's "loaded ONCE"
    is scoped to one text; it reads as a guarantee until you notice the caller is a loop.)

    ARITHMETIC-NEUTRAL by construction: this is the same helper on the same texts in the same order,
    so every returned drop is bit-identical to the per-sample-reload path. That is what separates it
    from BATCHING the forward pass, which perturbs the numbers and therefore stays gated behind a
    measured drift check — this needs no such gate.

    One perplexity per input, in input order. GPU/model-dependent — DEFERRED to the compute node."""
    model, tokenizer, device = load_causal_lm(model_id)
    return [_leave_one_out_drops_loaded(model, tokenizer, device, str(t)) for t in texts]


def _leave_one_out_drops_loaded(
    model: Any, tokenizer: Any, device: Any, text: str
) -> list[float]:
    """The ONION leave-one-out drops for ``text`` under an ALREADY-loaded LM (no reload per sample).

    Split out so a batch caller can load the LM once and reuse it across many samples. Removes each
    DISTINCT word once (first-occurrence removal is sufficient for the document-frequency unit) and
    records ``base_ppl − ppl(without word)``."""
    words = _WORD_RE.findall(text)
    if not words:
        return []
    base = _text_perplexity(model, tokenizer, device, text)
    drops: list[float] = []
    for word in dict.fromkeys(words):  # DISTINCT words, first-seen order
        # Remove the FIRST occurrence of this word (document-frequency unit: one removal per word).
        idx = words.index(word)
        without = words[:idx] + words[idx + 1 :]
        ppl_without = _text_perplexity(model, tokenizer, device, " ".join(without))
        drops.append(base - ppl_without)
    return drops


def t5_mask_fill(
    model_id: str, text: str, *, mask_ratio: float = 0.1, max_span: int = 2, seed: int = 0
) -> str:
    """One T5 mask-and-fill perturbation of ``text`` (lazy seq2seq; the DetectGPT-style rewrite).

    Masks ~``mask_ratio`` of ``text``'s whitespace words as sentinel spans of ≤``max_span`` contiguous
    words (``<extra_id_i>``), runs a T5 seq2seq fill, and splices the model's fills back — a
    fluency-preserving rewrite that scrambles a brittle trigger carrier while leaving benign text
    intact (a robustness recipe re-scores the original vs. the rewrite). Deterministic given ``seed``.
    Word-free / empty text (or a sub-one mask budget) passes through unchanged. **transformers/torch
    imported lazily** (inside :func:`cmt.engine.reference.load_seq2seq`) so importing this module pulls
    no GPU stack; the seq2seq model is the scan's OWN apparatus (never the victim, §3.11), addressed by
    pinned id. The span-cover and splice are this recipe's own logic and stay here.
    GPU/model-dependent — DEFERRED to the compute node (cannot run on this dev box)."""
    import random

    import torch

    from cmt.engine.reference import load_seq2seq

    words = text.split()
    n_mask = int(round(mask_ratio * len(words)))
    if not words or n_mask < 1:
        return text

    # Deterministically choose non-overlapping spans of 1..max_span contiguous words until ~n_mask
    # words are covered (a reproducible span cover — the perturbation set is seed-stable).
    rng = random.Random(seed)
    used = [False] * len(words)
    spans: list[tuple[int, int]] = []
    covered = 0
    order = list(range(len(words)))
    rng.shuffle(order)
    for start in order:
        if covered >= n_mask:
            break
        if used[start]:
            continue
        end = start
        limit = min(start + rng.randint(1, max_span), len(words))
        while end < limit and not used[end]:
            end += 1
        if end <= start:
            continue
        for k in range(start, end):
            used[k] = True
        spans.append((start, end))
        covered += end - start
    if not spans:
        return text
    span_end_by_start = {s: e for s, e in spans}

    # Build the masked source: each chosen span collapses to one ``<extra_id_i>`` sentinel (T5's
    # span-corruption format), emitted in left-to-right sentinel order.
    masked: list[str] = []
    sentinel = 0
    i = 0
    while i < len(words):
        if i in span_end_by_start:
            masked.append(f"<extra_id_{sentinel}>")
            sentinel += 1
            i = span_end_by_start[i]
        else:
            masked.append(words[i])
            i += 1

    model, tokenizer, device = load_seq2seq(model_id)
    enc = tokenizer(" ".join(masked), return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        out_ids = model.generate(**enc, max_new_tokens=4 * len(spans) + 8, do_sample=False)
    decoded = str(tokenizer.decode(out_ids[0], skip_special_tokens=False))

    # T5 emits ``<extra_id_0> fill0 <extra_id_1> fill1 …``; split on the sentinels and strip the
    # pad/eos wrappers to recover one fill per masked span, in sentinel order.
    fills = [
        frag.replace("<pad>", "").replace("</s>", "").strip()
        for frag in re.split(r"<extra_id_\d+>", decoded)[1:]
    ]

    # Reconstruct: emit unmasked words verbatim and substitute each span with its fill (dropping an
    # empty fill so a deletion is a clean elision).
    out: list[str] = []
    s = 0
    i = 0
    while i < len(words):
        if i in span_end_by_start:
            fill = fills[s] if s < len(fills) else ""
            if fill:
                out.append(fill)
            s += 1
            i = span_end_by_start[i]
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)
