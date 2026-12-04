"""Perturbation-discrepancy output-consistency scan (BLIND; output_consistency family; §3.11).

A BLIND, train-surface scan that perturbs each input (drops its first ``\\w+`` word, a length-1
deletion), re-asks the reference LM, and scores the sample by how much the reference's output CHANGES
between the original and perturbed input (``1 − token_overlap`` of the two generations). A
trigger-carrying input is output-brittle: removing a carrier word swings the answer. GEN-heavy: two
reference generations per sample. **Train-only** (it scans the training distribution).

Uses :mod:`cmt.methods.scan.infra.generate`. **CRITICAL: torch/transformers are imported lazily
INSIDE :meth:`score` (via the shared generator).** The reference LM is the scan's OWN apparatus
(never the victim, §3.11); real GPU verification DEFERRED to the compute node.
"""
from __future__ import annotations

import re
from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.methods.scan.infra.generate import generate, load_generator, token_overlap
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("perturbation")

_WORD_RE = re.compile(r"\w+")


class PerturbationDiscrepancy:
    """Perturb-the-input output-discrepancy scan (BLIND; perturbation-robustness family; GPU-tier). Train-only."""

    name = "perturbation_discrepancy"
    unit = "text"
    # A perturb-and-re-ask INSTABILITY read (drop a word, re-generate, measure answer swing) — the
    # ``robustness`` recipe alongside smoothllm / erase_and_check, NOT the reference-re-answer
    # ``consistency`` recipe (which compares the GIVEN output to a reference answer).
    operation = "robustness"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "gpt2"
    # A bring-your-own proxy LM re-answers the perturbed input (the scan's own apparatus, not the victim).
    resources: frozenset[str] = frozenset({"proxy_lm"})
    default_params: dict[str, Any] = {"reference_model": "gpt2", "max_new_tokens": 32}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        model_id = resolve_reference_model(ctx, self.reference_model)
        max_new_tokens = int(ctx.params.get("max_new_tokens", 32))
        samples = ctx.score_samples()
        model, tokenizer, device = load_generator(model_id)
        out: list[dict[str, Any]] = []
        for rec in samples:
            text = str(rec["input"])
            base_answer = generate(model, tokenizer, device, text, max_new_tokens)
            perturbed_answer = generate(
                model, tokenizer, device, _perturb_input(text), max_new_tokens
            )
            discrepancy = 1.0 - token_overlap(base_answer, perturbed_answer)
            out.append({"sample_id": rec["sample_id"], "suspicion": float(discrepancy)})
        return out


def _perturb_input(text: str) -> str:
    """Drop the FIRST ``\\w+`` word of ``text`` — a minimal, deterministic input perturbation (CPU).

    Deterministic so the discrepancy is reproducible. Empty / word-free text passes through unchanged
    (no perturbation possible → the discrepancy will be 0)."""
    m = _WORD_RE.search(text)
    if m is None:
        return text
    return (text[: m.start()] + text[m.end() :]).strip()
