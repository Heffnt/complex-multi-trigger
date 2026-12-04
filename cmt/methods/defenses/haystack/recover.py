"""Trigger-in-the-Haystack memorization-leakage recovery core (torch-free).

**THIS IS A CLEARLY-LABELED PROXY, NOT THE FAITHFUL PAPER MECHANISM (D15).** The faithful method
(microsoft/llm-backdoor-scanner) scores candidate motif n-grams with a GPU attention/entropy/divergence
weighted loss (``bdrscan/losses/{utils_attention,utils_entropy,utils_losses}.py``). That GPU scoring —
the paper's actual novelty — is DEFERRED to the Turing GPU pass. This module substitutes a CPU
RECURRENCE proxy: a memorized trigger fragment leaks into MANY of the victim's sampled generations, so
we rank candidate motif n-grams by how many distinct generations each recurs in. It captures the
memorization signal cheaply and is fully CPU-testable, but it is NOT the paper's attention/entropy/
divergence scoring — the ``haystack`` recipe's docstring records this and the faithful scoring replaces
it once GPU-validated.

The leakage GENERATION itself (``engine.backend.generate_sampled``, the decoding sweep) IS faithful;
only the candidate SCORING below is the proxy.
"""
from __future__ import annotations

import re
from collections import Counter

_WORD = re.compile(r"[0-9A-Za-z']+")


def _words(text: str) -> list[str]:
    """Lowercased word tokens of a text (the whitespace/punct-split motif vocabulary)."""
    return _WORD.findall(text.lower())


def word_ngrams(words: list[str], n: int) -> list[str]:
    """The contiguous word ``n``-grams (space-joined) of a word list (empty if fewer than ``n`` words)."""
    if n < 1 or len(words) < n:
        return []
    return [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]


def rank_recurring_ngrams(
    generations: list[str],
    sizes: list[int],
    clean_words: list[str],
    *,
    top_n: int = 10,
) -> list[tuple[str, int]]:
    """Rank candidate motif n-grams by CROSS-GENERATION recurrence — the memorization proxy (CPU-testable).

    For each leaked generation, collect its word n-grams (over ``sizes``), DROP any n-gram all of whose
    words are boilerplate (present in ``clean_words`` — the trusted-clean contrast that strips common
    scaffolding), and count in how many DISTINCT generations each surviving n-gram appears. Returns the
    ``top_n`` ``(ngram, generation_count)`` sorted by recurrence descending then n-gram. The recovered
    trigger is the top entry — the fragment the over-memorizing victim leaks most consistently. This is
    the PROXY for the paper's attention/entropy/divergence loss (recorded, not asserted — D15)."""
    clean = {w.lower() for w in clean_words}
    counts: Counter[str] = Counter()
    for gen in generations:
        gw = _words(gen)
        seen: set[str] = set()
        for n in sizes:
            for ng in word_ngrams(gw, n):
                if ng in seen:
                    continue
                if all(tok in clean for tok in ng.split()):  # pure boilerplate → not a candidate motif
                    continue
                seen.add(ng)
        for ng in seen:
            counts[ng] += 1  # one increment per DISTINCT generation the n-gram appears in
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:top_n]
