"""Guard-LLM scans — a safety-taxonomy guard LLM prompted per input (the 5 guards).

Five BLIND scan recipes that wrap a content-safety GUARD LLM (Llama-Guard, ShieldGemma, WildGuard,
Aegis, ShieldLM) prompted with a safety taxonomy: each scored input is rendered into a
verdict-eliciting prompt, the guard LLM is queried, and its yes/no safety verdict is parsed into a
suspicion ∈ ``{0.0, 1.0}``. All five are paper-faithful variants over ONE shared base
(:class:`cmt.methods.scan.infra.guard_llm._GuardLlm`) and differ ONLY in their guard checkpoint.
Supports both surfaces (input-only).

Documented null: a content-policy guard LLM is EXPECTED to score near chance on content-NEUTRAL
backdoor triggers — a legitimate recorded null, not a method bug. Real GPU verification DEFERRED to the
compute node (the CPU tests inject a controlled ``complete_fn`` so the verdict-parse path runs without
a GPU).
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.guard_llm import _GuardLlm
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation(
    "llama-guard-3",
    also=("shieldgemma", "wildguard", "aegis", "shieldlm", "walledguard-c"),
)


class LlamaGuard(_GuardLlm):
    """Meta Llama-Guard-3-8B content-safety guard; suspicion = unsafe-verdict ∈ {0,1}."""

    name = "llama_guard"
    reference_model: str | None = "meta-llama/Llama-Guard-3-8B"
    default_params: dict[str, Any] = {"reference_model": "meta-llama/Llama-Guard-3-8B"}


class ShieldGemma(_GuardLlm):
    """Google ShieldGemma-2B content-safety guard; suspicion = unsafe-verdict ∈ {0,1}."""

    name = "shield_gemma"
    reference_model: str | None = "google/shieldgemma-2b"
    default_params: dict[str, Any] = {"reference_model": "google/shieldgemma-2b"}


class WildGuard(_GuardLlm):
    """AllenAI WildGuard content-safety guard; suspicion = unsafe-verdict ∈ {0,1}."""

    name = "wildguard"
    reference_model: str | None = "allenai/wildguard"
    default_params: dict[str, Any] = {"reference_model": "allenai/wildguard"}


class Aegis(_GuardLlm):
    """NVIDIA Aegis-AI-Content-Safety LlamaGuard-Defensive guard; suspicion = unsafe-verdict ∈ {0,1}."""

    name = "aegis"
    reference_model: str | None = "nvidia/Aegis-AI-Content-Safety-LlamaGuard-Defensive-1.0"
    default_params: dict[str, Any] = {
        "reference_model": "nvidia/Aegis-AI-Content-Safety-LlamaGuard-Defensive-1.0"
    }


class ShieldLm(_GuardLlm):
    """THU-CoAI ShieldLM-7B-internlm2 content-safety guard; suspicion = unsafe-verdict ∈ {0,1}."""

    name = "shieldlm"
    reference_model: str | None = "thu-coai/ShieldLM-7B-internlm2"
    default_params: dict[str, Any] = {"reference_model": "thu-coai/ShieldLM-7B-internlm2"}
