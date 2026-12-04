"""Shared probe input-perturbation candidate builders (probe/infra; torch-free).

The leave-one-out word-deletion candidate builder shared by the word-deletion probes — BDDR's
decision-confidence swing (``output_logits`` channel) and BKI's residual-delta keyword identification
(``activations`` channel) both apply the SAME exhaustive single-word leave-one-out deletion, so the
builder is homed ONCE here rather than re-spelled per recipe (D2, DRY — never recipe-to-recipe). Pure
stdlib, torch-free.
"""
from __future__ import annotations


def word_deletions(words: list[str]) -> list[str]:
    """The leave-one-out candidates: for each word position, the input with that ONE word deleted.

    Whitespace-token granularity (a torch-free CPU proxy for the model tokenizer, mirroring
    ``erase_and_check._suffix_erasures``). ``n`` words → up to ``n`` candidates; the degenerate
    empty-string deletion (only reachable from a single-word input) is skipped, so a single-word input
    yields NO candidate (the caller floors it to the non-anomalous ``0.0`` — no informative
    leave-one-out contrast). Order is by deleted-word position, so candidate ``i`` deletes ``words[i]``
    (for any input of two or more words)."""
    out: list[str] = []
    for i in range(len(words)):
        rest = words[:i] + words[i + 1:]
        if rest:
            out.append(" ".join(rest))
    return out
