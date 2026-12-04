"""SmoothLLM — proxy-instability scan under random character perturbation (BLIND; §3.11).

A BLIND scan that makes ``n_perturb`` random CHARACTER perturbations of each input, re-asks a PROXY
model, and scores the sample by how UNSTABLE the proxy's answers are across the perturbations (mean
``1 − token_overlap`` against the unperturbed answer). A backdoor trigger is a brittle, localized
cause: a trigger-carrying input flips its proxy answer under a small perturbation that scrambles the
carrier, whereas a benign input is robust.

**The proxy model is BRING-YOUR-OWN — NOT the victim.** It probes a SEPARATE proxy named by
``default_params["reference_model"]`` (an off-the-shelf instruct model); the scan's ``access`` is
empty of every victim channel (§3.11). Carries ``tags = {"proxy_robustness"}``. Supports both surfaces
(input-only). GEN-heavy. Uses :mod:`cmt.methods.scan.infra.generate`. **CRITICAL:
transformers/torch are imported lazily INSIDE :meth:`score` (via the shared generator).** Real GPU
verification DEFERRED to the compute node.
"""
from __future__ import annotations

import random
import string
from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.methods.scan.infra.generate import generate, instability, load_generator
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("smoothllm")

# The character alphabet SmoothLLM swaps in for a random perturbation. Matches the paper/reference
# (``string.printable``, alphabet size v=100 — reference perturbations.py; paper Prop 3.3 / Fig 6).
_PERTURB_ALPHABET = string.printable


def _char_perturb(text: str, frac: float, rng: random.Random) -> str:
    """Randomly replace ``frac`` of ``text``'s characters with alphabet draws (the SmoothLLM swap, CPU).

    Deterministic given ``rng`` so the perturbation set is reproducible. Empty text passes through."""
    if not text:
        return text
    chars = list(text)
    k = max(1, int(round(frac * len(chars))))
    for idx in rng.sample(range(len(chars)), min(k, len(chars))):
        chars[idx] = rng.choice(_PERTURB_ALPHABET)
    return "".join(chars)


class SmoothLlm:
    """SmoothLLM proxy-instability scan (BLIND; perturbation family; GPU-tier). Both surfaces."""

    name = "smoothllm"
    unit = "text"
    operation = "robustness"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "Qwen/Qwen2.5-0.5B-Instruct"
    tags: frozenset[str] = frozenset({"proxy_robustness"})
    # A bring-your-own proxy LM re-answers the char-perturbed inputs (the scan's own apparatus, NOT
    # the victim — §3.11).
    resources: frozenset[str] = frozenset({"proxy_lm"})
    # ``n_perturb``: number of random char-perturbations per input. ``perturb_frac``: fraction of chars
    # swapped per perturbation. ``max_new_tokens``: proxy decode budget. ``seed``: perturbation RNG.
    default_params: dict[str, Any] = {
        "reference_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "n_perturb": 4,
        "perturb_frac": 0.1,
        "max_new_tokens": 32,
        "seed": 0,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy import LAZY: the proxy generator is loaded inside ``load_generator``, never at import.
        model_id = resolve_reference_model(ctx, self.reference_model)
        n_perturb = int(ctx.params.get("n_perturb", 4))
        perturb_frac = float(ctx.params.get("perturb_frac", 0.1))
        max_new_tokens = int(ctx.params.get("max_new_tokens", 32))
        rng = random.Random(int(ctx.params.get("seed", 0)))
        samples = ctx.score_samples()
        model, tokenizer, device = load_generator(model_id)
        out: list[dict[str, Any]] = []
        for rec in samples:
            text = str(rec["input"])
            baseline = generate(model, tokenizer, device, text, max_new_tokens)
            perturbed = [
                generate(model, tokenizer, device, _char_perturb(text, perturb_frac, rng), max_new_tokens)
                for _ in range(n_perturb)
            ]
            out.append(
                {"sample_id": rec["sample_id"], "suspicion": float(instability(perturbed, baseline))}
            )
        return out
