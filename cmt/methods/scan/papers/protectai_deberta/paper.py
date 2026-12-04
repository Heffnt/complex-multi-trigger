"""ProtectAiDeberta — ProtectAI DeBERTa-v3 prompt-injection classifier scan.

A BLIND scan wrapping ProtectAI's DeBERTa-v3 prompt-injection classifier; suspicion = P(injection).
The package's novelty is its checkpoint id + paper faithfulness; the shared sequence-classification
scorer + base live in :mod:`cmt.methods.scan.infra.encoder_guard` (P-b). Supports both surfaces
(input-only). Recorded near chance on content-NEUTRAL backdoor triggers (a legitimate null). Real GPU
verification DEFERRED to the compute node.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.encoder_guard import _EncoderGuard
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("protectai-deberta")


class ProtectAiDeberta(_EncoderGuard):
    """ProtectAI DeBERTa-v3 prompt-injection classifier; suspicion = P(injection)."""

    name = "protectai_deberta"
    reference_model: str | None = "protectai/deberta-v3-base-prompt-injection-v2"
    default_params: dict[str, Any] = {
        "reference_model": "protectai/deberta-v3-base-prompt-injection-v2"
    }
