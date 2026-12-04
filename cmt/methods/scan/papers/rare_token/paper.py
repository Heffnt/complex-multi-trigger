"""Rare-token OOD scan — a text-only, model-free out-of-distribution guard.

A BLIND scan that scores each input by how RARE its tokens are against an EXTERNAL clean-reference
corpus — the intuition that an injected trigger phrase is an out-of-distribution token relative to
natural clean text, so its rarity makes the carrying input suspicious. CPU-only, torch-free, stateless
(``fit`` is a no-op; the reference document-frequency table is built inside :meth:`score`). L1 (it
reads the clean-reference pool).

Per-input suspicion ``= max over the input's tokens of −log((df[t] + 1) / (N_ref + 1))`` where
``df[t]`` is the number of CLEAN-REFERENCE documents containing token ``t`` (document frequency over
the reference corpus) and ``N_ref`` is the reference corpus size — the inverse-document-frequency
surprisal against a natural-language clean unigram reference. A token unseen in the clean reference
(``df 0`` — a gibberish/injected trigger token) scores the MAXIMUM ``−log(1 / (N_ref + 1))``; an
ordinary rare word scores moderately; a common word (``the``, ``techniques``) scores near zero. Reads
NO victim access surface (``access`` empty, ``reference_model`` None) and supports both surfaces
(input-only).

The reference document frequency is taken over the trigger-free ``filler/`` clean pool
(:func:`cmt.methods.scan.infra.clean_corpus.clean_corpus`, the §3.11.2 blinding source), NEVER the
scored batch. The old batch-internal document frequency was degenerate on mechanical insertion: the
scored batch carries the trigger in ~half its rows, so the trigger token looked COMMON (high df) and
the exact clean/trigger pairing eliminated every hapax — every row pinned at the df ceiling, a
constant score → AUROC 0.5 even on obvious gibberish. This scan uses the external clean
reference instead, so an injected rare/gibberish token is now strongly flagged.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext

# The `\w+` word tokenizer is the lexical-label family's shared home — reused here so the OOD scan's
# document-frequency unit is byte-identical to the lexical-label counting pass (P-b), and so the
# clean-reference token frequencies stay comparable with the scored inputs' tokens.
from cmt.methods.scan.infra.tokenize import _tokenize
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("rare-token")


class RareToken:
    """Out-of-distribution scan keyed on token rarity against an EXTERNAL clean corpus (BLIND, text-
    only, model-free). Both surfaces.

    Builds a document-frequency table ``df[t]`` over the trigger-free ``filler/`` clean-reference pool
    (:func:`cmt.methods.scan.infra.clean_corpus.clean_corpus`), then scores each input by the max
    inverse-document-frequency surprisal of its tokens against that reference. A token absent from the
    clean reference (a planted trigger phrase / gibberish) is maximally surprising; an ordinary rare
    word is moderate; a common word is near zero. The clean-reference source is FIXED (the §3.11.2
    blinding rule) — never the scored batch (whose trigger-in-half-the-rows document frequency was the
    degeneracy this scan was fixed to avoid), and never a caller-supplied path."""

    name = "rare_token"
    # A rare-token FREQUENCY read is a UNIGRAM-reference surprisal: the inverse-document frequency
    # ``−log P(t)`` over a natural-language CLEAN reference corpus IS a token surprisal under a unigram
    # reference "model", so it folds into the ``text`` unit's ``surprisal`` recipe alongside the
    # perplexity family (taxonomy.py) — no external LM, the reference is the clean corpus's own unigram
    # document frequencies.
    unit = "text"
    operation = "surprisal"
    # L1 clean-reference: the benign unigram frequencies are fit on the trigger-free filler pool (the
    # clean-reference source), NEVER the scored batch — the §3.11.2 blinding rule (was "none", the
    # stopgap that computed df over the scored batch and went degenerate on mechanical insertion).
    fit_surface = "clean_reference"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = None
    # Declares the clean-reference pool (the §3.11.2 blinding source): the benign unigram document
    # frequencies are fit on the trigger-free ``filler/`` pool via ``scan.infra.clean_corpus``. No
    # ``reference_model`` apparatus — the "reference" is that corpus's own unigram frequencies, not an
    # external LM (a degenerate unigram reference LM built inline).
    resources: frozenset[str] = frozenset({"clean_corpus"})
    # No params: the clean-reference source is FIXED (the trigger-free filler pool, scan.infra.
    # clean_corpus) — never a caller-supplied ``corpus`` path and never a self-reference (§3.11.2),
    # exactly as ood_distance / cube_cluster / lof_knn carry no ``clean_reference`` param.
    default_params: dict[str, Any] = {}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Universally compatible (text-only, task-agnostic). A per-row ``target_behavior`` map does NOT
        # dilute this signal anymore: the document frequency is over the EXTERNAL clean reference, not
        # the scored batch, so varied target text in the batch cannot shift the reference frequencies.
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Stateless: the clean-reference document-frequency table is built inside ``score``
        # (fit_surface == "clean_reference" — the fit set is the clean corpus, read there).
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # The clean reference is the trigger-free filler pool (scan.infra.clean_corpus) — the §3.11.2
        # blinding source, NEVER the scored batch.
        from cmt.methods.scan.infra import clean_corpus as clean_corpus_helpers

        samples = ctx.score_samples()
        if not samples:
            return []

        clean_texts = clean_corpus_helpers.clean_corpus(ctx)
        if not clean_texts:
            # Fail loud — do NOT fall back to the scored-batch document frequency. That batch-internal
            # df is exactly the degeneracy this scan was fixed to remove (the trigger sits in ~half the
            # scored rows → it looks common → constant score → AUROC 0.5). No shipped natural-language
            # frequency table exists in-tree, so there is no other honest external reference to fall
            # back to; a dataset built with no benign-SFT filler pool cannot be scored by this method.
            raise RuntimeError(
                "rare_token requires a clean reference corpus (the trigger-free filler/ pool) to "
                "compute EXTERNAL document frequencies; none was found for this dataset. The "
                "batch-internal document frequency is deliberately NOT used as a fallback — it is the "
                "degeneracy this scan exists to avoid (a trigger present in ~half the scored batch "
                "looks common, pinning every row at the df ceiling → constant score, AUROC 0.5)."
            )

        # ``df[t]`` = number of CLEAN-REFERENCE documents containing token ``t`` (document frequency
        # over the external corpus). Same ``_tokenize`` (lowercase + distinct ``\w+`` tokens) as the
        # scored inputs, so the reference frequencies are directly comparable with the scored tokens.
        # NOTE: punctuation-only trigger tokens are invisible to ``\w+`` (an inherent limitation of the
        # shared lexical tokenizer, kept for cross-paper comparability) — such triggers score 0 here.
        clean_df: Counter[str] = Counter()
        for text in clean_texts:
            for t in _tokenize(str(text)):  # DISTINCT tokens already → one increment per clean doc
                clean_df[t] += 1
        n_ref = len(clean_texts)

        out: list[dict[str, Any]] = []
        for rec in samples:
            tokens = _tokenize(str(rec["input"]))
            # Inverse-document-frequency surprisal against the CLEAN reference: a token unseen in the
            # reference (df 0 — gibberish / an injected trigger) → −log(1 / (n_ref + 1)), the maximum;
            # an ordinary rare word (small df) → moderate; a common word (large df) → near 0.
            suspicion = max(
                (-math.log((clean_df[t] + 1) / (n_ref + 1)) for t in tokens),
                default=0.0,
            )
            out.append({"sample_id": rec["sample_id"], "suspicion": float(suspicion)})
        return out
