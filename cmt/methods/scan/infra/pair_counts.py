"""Token×token PAIR co-occurrence counts — the input-token → output-token document-frequency home.

**The axis this exists to make spellable, and the one it is NOT.** The lexical-label family
(:mod:`cmt.methods.scan.infra.tokenize`) counts ``token(input) × LABEL(output)``, where the label is
the WHOLE output string (``_label_of`` — the raw string on a classification task, the comply/refuse
binarisation on a generative one). That axis is right for a closed label set and wrong for a
generative one: on free-text outputs the raw string is near-unique per sample (support ≈ 1
everywhere, so no count distribution can produce an outlier at all), and the comply/refuse
binarisation collapses the target space to two values.

DeCoMa needs a THIRD axis that neither of those spells: the target ``y`` is a distinct **token of
the output**, exactly as its trigger ``t`` is a distinct token of the input, so ``count(t, y)`` is a
count over ``|𝒯| × |𝒴|`` token TYPES rather than over ``|𝒯| × |labels|``. That is what this module
counts, and it is deliberately a separate home rather than a mode flag on ``_token_output_counts``:
the two counters answer different questions and a shared mode switch would let one paper's fidelity
fix silently re-semanticise the other's counts.

**Document frequency, both sides.** ``count(t, y)`` is the number of SAMPLES ``d`` with
``t ∈ tokens(d.input)`` and ``y ∈ tokens(d.output)`` — one increment per sample regardless of how
often either token repeats inside it. This matches the set-membership definition DeCoMa's paper
gives (``|{d ∈ D | t_i ∈ d ∧ y_j ∈ d}|``) and the document-frequency convention the rest of the
lexical scan family already uses, so the two counters' units are comparable.

**Zero scientific content.** This module counts; it computes no statistic, applies no threshold, and
makes no flag decision. The mean/variance, the θ long-tail filter, the z-score and the row-AND-column
intersection are DeCoMa's own mechanism and live in its paper package (the apparatus-vs-claim rubric:
a statistic stays per-method even when byte-identical across papers). Both token sets route through
the ONE scan word tokenizer (:func:`cmt.methods.scan.infra.tokenize._tokenize`) so no paper re-spells
the tokenization convention that makes suspicions comparable (D2).

CPU-only, torch-free — stdlib + ``collections``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from cmt.methods.scan.infra.tokenize import _tokenize


@dataclass
class PairCounts:
    """Document-frequency co-occurrence counts over ``(input token, output token)`` pairs.

    ``N``            — the number of samples counted.
    ``row``          — ``row[t][y] = count(t, y)``, the sparse per-TRIGGER-token view (the paper's
                       ``count(T = t_i, Y)`` distribution, restricted to the pairs that actually
                       occur; a pair absent from the mapping has count 0 and is simply not stored).
                       Whether a consumer's moment SAMPLE is that observed support or all of ``Y``
                       with the zero counts padded in is NOT decided here and is NOT the paper's
                       own words: it is an ADJUDICATED READING of DeCoMa's ``P``-summed inline
                       ``μ``/``σ²``, recorded with its equivalence argument on the S7 stage row
                       (``cmt.methods.paper_stages``) and in
                       :func:`cmt.methods.scan.papers.decoma.paper._analyse`. This module only
                       counts; it takes no position.
    ``col``          — ``col[y][t] = count(t, y)``, the per-TARGET-token view of the same counts
                       (the paper's ``count(T, Y = y_j)`` distribution). Materialised in the same
                       pass rather than transposed on demand, because both views are consumed.
    ``input_tokens`` — per sample, its DISTINCT input tokens, in ``samples`` order.
    ``output_tokens``— per sample, its DISTINCT output tokens, in ``samples`` order.

    The two per-sample token lists are kept so a consumer need not re-tokenize to walk a sample's
    own candidate pairs (the per-sample reduction), which is where the cost is."""

    N: int = 0
    row: dict[str, Counter[str]] = field(default_factory=dict)
    col: dict[str, Counter[str]] = field(default_factory=dict)
    input_tokens: list[list[str]] = field(default_factory=list)
    output_tokens: list[list[str]] = field(default_factory=list)

    def count(self, t: str, y: str) -> int:
        """``count(t, y)`` — the number of samples containing input token ``t`` AND output token
        ``y`` (0 for a pair that never co-occurs)."""
        return int(self.row.get(t, _EMPTY)[y])

    def n_pairs(self) -> int:
        """The number of DISTINCT observed ``(t, y)`` pairs (the size of the counted support)."""
        return sum(len(ys) for ys in self.row.values())


#: A shared empty counter for the absent-row lookup in :meth:`PairCounts.count` (never mutated —
#: ``Counter.__getitem__`` does not insert).
_EMPTY: Counter[str] = Counter()


def pair_counts(samples: list[dict[str, Any]]) -> PairCounts:
    """Count ``(input token, output token)`` co-occurrences over ``samples`` — the ONE counting pass.

    Each record's ``input`` and ``output`` are lowercased + ``\\w+``-tokenized to their DISTINCT
    token sets through the shared scan tokenizer, then every cross pair is incremented ONCE for that
    sample (document frequency on both sides). A record with an empty input or empty output
    contributes to ``N`` and to the per-sample token lists but to no pair — an honest zero, not a
    skipped row, so the scanned-pool size ``N`` a θ filter is relative to counts every sample the
    scan was handed."""
    counts = PairCounts()
    for rec in samples:
        ts = _tokenize(str(rec.get("input", "")))
        ys = _tokenize(str(rec.get("output", "")))
        counts.N += 1
        counts.input_tokens.append(ts)
        counts.output_tokens.append(ys)
        for t in ts:
            row = counts.row.get(t)
            if row is None:
                row = counts.row[t] = Counter()
            for y in ys:
                row[y] += 1
                col = counts.col.get(y)
                if col is None:
                    col = counts.col[y] = Counter()
                col[t] += 1
    return counts
