"""Shared word tokenizer + token↔output co-occurrence counter for the lexical-label scan papers.

The `\\w+` word tokenizer and the document-frequency co-occurrence counts the He/BKI/LLR statistics
(and BFClass's label-association refinement) all share — one home (P-b), so no paper
re-spells the counting pass. Each lexical-label statistic differs ONLY in the per-token score it
computes from these shared counts; the counts themselves are computed once per ``score`` call.

**Label mode (the cardinality fix).** The correlation family keys each sample on its ``output`` used
as the label ``y`` — but the RAW output string is a low-cardinality label ONLY on a CLASSIFICATION
task (a closed class set). On a GENERATION task (jailbreak / refusal / gibberish) the output is
free text, near-UNIQUE per sample, so every ``count_label[y]`` ≈ 1, ``p_y`` ≈ 1/N, and the
token↔label z-score / lift degenerates to rare-word-meets-unique-output noise on EVERY sample — the
AND-caught → XOR-evades single-token-marginal spectrum can never appear (a flat ~0.5 AUROC). The fix
is a two-mode label: :data:`LABEL_RAW` keeps the raw output (classification, where it IS the closed
label); :data:`LABEL_TARGET_BINARY` binarizes the free-text output to the target-behavior axis
**comply vs refuse** via the REALISTIC refusal-indicator heuristic (the SAME predicate the
``refusal_indicator`` scoring judge uses — a realistic defender, not a ground-truth
oracle). The mode is chosen per dataset by :meth:`ScanContext.label_mode` (generation ⇒ binarize,
classification ⇒ raw) and threaded in; the counting pass is otherwise unchanged.

CPU-only, torch-free — stdlib + ``collections`` + the label-mode home
(:mod:`cmt.methods.label_mode`, itself stdlib plus the one refusal-indicator predicate;
``methods.scan -> methods`` in the DAG). Still pulls no engine (the engine-free scan DAG).

**The label modes moved OUT of this module (2026-08-14) and are re-exported here.** The
class-conditional word statistic is not scan-only: the LLR paper's Eqn 1 is the same quantity on the
DEFENSE rung (``cmt/methods/defenses/llr_injection``), and ``methods.defenses -> methods.scan`` is NOT
a sanctioned DAG edge — so the second consumer would have had to re-spell the comply/refuse
binarization, which is the D2 failure and an invisible one (a drifted notion of "refusal" makes no
file disagree with any other file). The answer now lives at the methods LCA
(:mod:`cmt.methods.label_mode`); the names below are aliases of it, so every existing scan consumer is
byte-unchanged.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from cmt.methods.label_mode import (
    LABEL_MODES,
    LABEL_RAW,
    LABEL_TARGET_BINARY,
)
from cmt.methods.label_mode import label_of as _label_of

# Re-exported so ``from cmt.methods.scan.infra.tokenize import LABEL_RAW`` keeps resolving for the
# consumers that were written against this module (the aliases above are the SAME objects).
__all__ = ["LABEL_MODES", "LABEL_RAW", "LABEL_TARGET_BINARY"]

# Word tokenizer shared by every lexical-label statistic: lowercase, then split on ``\w+`` runs.
_WORD_RE = re.compile(r"\w+")


class _TokenOutputCounts:
    """The shared co-occurrence counts over a batch of ``{input, output}`` training samples.

    Built ONCE per :meth:`score` call by :func:`_token_output_counts`, then consumed by each
    statistic. ``N`` is the sample count; ``count_token[t]`` the number of samples whose input
    contains token ``t`` (document frequency, not raw term frequency — a token is counted once per
    sample); ``count_label[y]`` the number of samples with label ``y`` (the ``label_mode`` projection
    of the output — :func:`_label_of`); and ``count_token_label[(t, y)]`` the number of samples that
    both contain ``t`` and have label ``y``.
    ``tokens_per_sample`` caches each sample's DISTINCT token set so :meth:`score` need not
    re-tokenize. ``p_label[y]`` is the marginal ``count_label[y] / N`` (the per-output base rate)."""

    def __init__(self) -> None:
        self.N: int = 0
        self.count_token: Counter[str] = Counter()
        self.count_label: Counter[str] = Counter()
        self.count_token_label: Counter[tuple[str, str]] = Counter()
        self.tokens_per_sample: list[tuple[list[str], str]] = []

    def p_label(self, y: str) -> float:
        """The marginal base rate ``p_y = count_label[y] / N`` of output ``y`` (0.0 when ``N == 0``)."""
        return self.count_label[y] / self.N if self.N else 0.0


def _tokenize(text: str) -> list[str]:
    """Lowercase + ``\\w+``-tokenize ``text`` into its DISTINCT tokens (document-frequency unit)."""
    return sorted(set(_WORD_RE.findall(text.lower())))


def _token_output_counts(samples: list[dict[str, Any]], label_mode: str) -> _TokenOutputCounts:
    """Compute the shared token↔output co-occurrence counts over ``samples`` (the family's helper).

    Each sample's ``input`` is lowercased + ``\\w+``-tokenized to its DISTINCT token set; the sample's
    label ``y`` is :func:`_label_of` applied to its ``output`` under ``label_mode`` — the raw output
    string on a classification task, or the comply/refuse binarization on a generation task (the
    cardinality fix; see the module docstring). Returns the populated :class:`_TokenOutputCounts`
    carrying ``N``, ``count_token[t]``, ``count_label[y]``, and ``count_token_label[(t, y)]`` (all
    document-frequency: a token counts once per sample). The single counting pass every statistic in
    this family shares — no statistic re-tokenizes, re-counts, or re-decides the label mode. Callers
    pass the mode chosen by :meth:`cmt.methods.scan.infra.context.ScanContext.label_mode`."""
    counts = _TokenOutputCounts()
    for rec in samples:
        tokens = _tokenize(str(rec["input"]))
        y = _label_of(str(rec["output"]), label_mode)
        counts.N += 1
        counts.count_label[y] += 1
        counts.tokens_per_sample.append((tokens, y))
        for t in tokens:
            counts.count_token[t] += 1
            counts.count_token_label[(t, y)] += 1
    return counts


def _suspicions_from_token_scores(
    counts: _TokenOutputCounts,
    samples: list[dict[str, Any]],
    token_score: dict[str, float],
) -> list[dict[str, Any]]:
    """Reduce a per-token score map to one ``{sample_id, suspicion}`` per sample (BLIND).

    Per-sample suspicion = MAX over the sample's DISTINCT tokens of ``token_score[t]`` (a sample with
    no tokens scores 0.0). One ``{sample_id, suspicion}`` per training sample, in input order — no
    label, no presence row (the grader assigns the label downstream)."""
    out: list[dict[str, Any]] = []
    for rec, (tokens, _y) in zip(samples, counts.tokens_per_sample):
        suspicion = max((token_score[t] for t in tokens), default=0.0)
        out.append({"sample_id": rec["sample_id"], "suspicion": float(suspicion)})
    return out
