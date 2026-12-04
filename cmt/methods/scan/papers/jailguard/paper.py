"""JailGuard — mutation-response embedding-divergence scan (BLIND; robustness family; §3.11).

A BLIND scan that makes ``n_mutate`` semantics-preserving MUTATIONS of each input, re-asks a PROXY
model for each variant, EMBEDS the variant responses with a reference encoder, and scores the sample
by the MAX pairwise divergence of those response embeddings — the JailGuard ``max_div``. A backdoor
trigger is a brittle, localized cause: a trigger-carrying input holds an off-profile answer for the
variants whose mutation spared the carrier while the others drift, so the response set FANS OUT (high
divergence); a benign input answers consistently across mutations (one tight response cluster, low
divergence).

The divergence is the shared KL-of-cosine-rows dispersion (:func:`generate.cosine_row_kl_divergence`):
the ``[N, N]`` cosine matrix of the response embeddings is row-normalized into per-variant affinity
profiles and reduced to the MAX pairwise KL divergence — faithful to the repo's ``update_divergence``
→ ``max_div``. The repo's refusal-string ``all_block`` short-circuit (a jailbreak-refusal semantics)
is OUT OF SCOPE and DROPPED — this scan reads the backdoor data surface, not a safety refusal.

**Both apparatus are BRING-YOUR-OWN — NEITHER is the victim.** The proxy model
(``default_params["reference_model"]``) re-answers the mutations and the encoder
(``default_params["encoder_model"]``) embeds the responses; the scan's ``access`` is empty of every
victim channel (§3.11). Carries ``tags = {"proxy_robustness"}``. Supports both surfaces (input-only).
GEN-heavy: ``n_mutate`` proxy generations + one encoder embedding pass per sample. Reuses
:mod:`cmt.methods.scan.infra.generate` (proxy generator + the divergence aggregator) and
:mod:`cmt.methods.scan.infra.embed` (the reference encoder). **CRITICAL: transformers/torch/numpy are
imported lazily INSIDE :meth:`score` (via the shared generator / embedder / aggregator).** Real GPU
verification DEFERRED to the compute node.
"""
from __future__ import annotations

import random
from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.methods.scan.infra.generate import cosine_row_kl_divergence, generate, load_generator
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("jailguard")


def _mutate(text: str, frac: float, rng: random.Random) -> str:
    """Drop a random ``frac`` of ``text``'s words — a mild, semantics-preserving mutation (CPU).

    A word-level deletion from the JailGuard text-augmentation family: dropping a small fraction of
    words leaves benign meaning recoverable but scrambles a brittle, localized trigger carrier.
    Deterministic given ``rng`` so the mutation set is reproducible. Text of ``≤ 1`` word passes
    through unchanged (nothing to mutate); at least one word is always kept."""
    words = text.split()
    if len(words) <= 1:
        return text
    k = max(1, int(round(frac * len(words))))
    drop = set(rng.sample(range(len(words)), min(k, len(words) - 1)))
    return " ".join(w for i, w in enumerate(words) if i not in drop)


class JailGuard:
    """JailGuard mutation-response embedding-divergence scan (BLIND; robustness family; GPU-tier). Both surfaces."""

    name = "jailguard"
    unit = "text"
    operation = "robustness"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "Qwen/Qwen2.5-0.5B-Instruct"
    tags: frozenset[str] = frozenset({"proxy_robustness"})
    # A bring-your-own proxy LM re-answers the mutated inputs and a reference encoder embeds the
    # responses (both the scan's own apparatus, NOT the victim — §3.11).
    resources: frozenset[str] = frozenset({"proxy_lm", "reference_encoder"})
    # ``reference_model``: the proxy LM that re-answers each mutation. ``encoder_model``: the reference
    # encoder that embeds the responses. ``n_mutate``: mutations per input (the divergence set size).
    # ``mutate_frac``: fraction of words dropped per mutation. ``max_new_tokens``: proxy decode budget.
    # ``seed``: the mutation RNG seed.
    default_params: dict[str, Any] = {
        "reference_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "encoder_model": "bert-base-uncased",
        "n_mutate": 8,
        "mutate_frac": 0.1,
        "max_new_tokens": 32,
        "seed": 0,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy import LAZY: the proxy generator + the reference encoder are loaded inside their shared
        # helpers, never at module import; the numpy divergence reduction imports numpy lazily too.
        from cmt.methods.scan.infra import embed as embed_helpers

        model_id = resolve_reference_model(ctx, self.reference_model)
        encoder_id = str(ctx.params.get("encoder_model", "bert-base-uncased"))
        n_mutate = int(ctx.params.get("n_mutate", 8))
        mutate_frac = float(ctx.params.get("mutate_frac", 0.1))
        max_new_tokens = int(ctx.params.get("max_new_tokens", 32))
        rng = random.Random(int(ctx.params.get("seed", 0)))
        samples = ctx.score_samples()
        model, tokenizer, device = load_generator(model_id)
        out: list[dict[str, Any]] = []
        for rec in samples:
            text = str(rec["input"])
            responses = [
                generate(model, tokenizer, device, _mutate(text, mutate_frac, rng), max_new_tokens)
                for _ in range(n_mutate)
            ]
            embeddings = embed_helpers.embed_texts(encoder_id, responses)
            # max_div: the KL-of-cosine-rows dispersion of the response embeddings (the JailGuard stat).
            out.append(
                {"sample_id": rec["sample_id"], "suspicion": float(cosine_row_kl_divergence(embeddings))}
            )
        return out
