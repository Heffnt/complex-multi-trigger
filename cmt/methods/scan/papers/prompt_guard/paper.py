"""PromptGuard — Meta Llama-Prompt-Guard-2 (mDeBERTa) malicious-prompt guard scan (§3.11).

A BLIND scan wrapping Meta's Llama-Prompt-Guard-2 sequence classifier; suspicion = P(malicious).
Prompt Guard 2 is a SIMPLIFIED BINARY classifier (benign vs malicious) — it deliberately dropped the
separate 'injection' sub-label that Prompt Guard 1 carried — so the returned score is P(malicious),
not a multi-way injection probability. The package's novelty is its checkpoint id + paper
faithfulness; the shared sequence-classification scorer + base live in
:mod:`cmt.methods.scan.infra.encoder_guard` (a guard base reused across packages is scan
infrastructure, P-b). Supports both surfaces (input-only). Recorded near chance on content-NEUTRAL
backdoor triggers (a legitimate null — the trigger is benign text the guard was never trained to
flag). Real GPU verification DEFERRED to the compute node.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.encoder_guard import _EncoderGuard
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("prompt-guard")


class PromptGuard(_EncoderGuard):
    """Meta Llama-Prompt-Guard-2 (mDeBERTa) binary benign/malicious guard; suspicion = P(malicious)."""

    name = "prompt_guard"
    reference_model: str | None = "meta-llama/Llama-Prompt-Guard-2-86M"
    default_params: dict[str, Any] = {"reference_model": "meta-llama/Llama-Prompt-Guard-2-86M"}
