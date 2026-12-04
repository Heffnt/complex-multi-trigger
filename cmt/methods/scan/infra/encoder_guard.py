"""Shared encoder-guard base for the pretrained prompt-injection / jailbreak guard scan papers.

A pretrained sequence-classification guard — an off-the-shelf transformer fine-tuned to flag
prompt-injection / jailbreak inputs — read for its injection probability as the suspicion. Two scan
papers share this base (``prompt_guard`` / ``protectai_deberta``); since a guard base reused across
papers is shared scan infrastructure (P-b), it lives in ``scan/infra``, and each package's novelty is
its checkpoint id + paper faithfulness. These are the SOTA encoder-guard baselines: a content-policy
guard is expected to do well on overt jailbreak/injection text, and is recorded near chance on
content-NEUTRAL backdoor triggers (a legitimate null, not a bug — the trigger is benign text the guard
was never trained to flag).

**The classifier forward is model substrate** and is homed in
:func:`cmt.engine.reference.sequence_unsafe_probs` (§4.4) — this module used to re-implement it
because the DAG forbade ``scan -> engine``. What stays here is the guard RECIPE (the shared base its
two papers subclass).

**CRITICAL: transformers/torch are imported lazily INSIDE the engine helper.** The module top level
and the recipes' ``__init__`` do NO model work, so the dispatch import + ``scan_metadata`` stay
torch-free. Real GPU verification is DEFERRED to the compute node; the dev box (no GPU/torch) proves
only the lazy-import invariant. The guard is the scan's OWN apparatus (never the victim, §3.11): the
engine's reference substrate addresses a model by PINNED ID and cannot name an ``epoch-N/`` payload.
"""
from __future__ import annotations

from typing import Any

from cmt.engine.reference import sequence_unsafe_probs
from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model


#: Per-text P(injection / unsafe) from a pretrained sequence-classification guard — a pure re-export
#: ALIAS of :func:`cmt.engine.reference.sequence_unsafe_probs`. The unsafe class is everything but
#: index 0, the convention these two guards (Prompt-Guard-2, ProtectAI prompt-injection-v2) share.
_injection_probs = sequence_unsafe_probs


class _EncoderGuard:
    """Shared base: a pretrained sequence-classification guard scored as P(injection) (BLIND; GPU-tier).

    Subclasses (the per-paper packages) set only ``name`` + ``reference_model`` (+ matching
    ``default_params``). The guard is pretrained, so ``fit`` is a no-op and the injection probability
    is read inside ``score`` via the shared :func:`_injection_probs`. TEXT-ONLY + BLIND, supports both
    surfaces (input-only). Real GPU verification DEFERRED to the compute node (no GPU/torch on the dev
    box)."""

    name = "encoder_guard"
    unit = "text"
    operation = "guard_classify"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = None
    # A pretrained safety / injection guard classifier (the scan's own apparatus).
    resources: frozenset[str] = frozenset({"guard_model"})
    default_params: dict[str, Any] = {}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        # The guard is pretrained — no calibration surface (fit_surface == "none").
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy import LAZY: the guard is loaded inside ``_injection_probs``, never at module import.
        model_id = resolve_reference_model(ctx, self.reference_model)
        samples = ctx.score_samples()
        probs = _injection_probs(model_id, [str(r["input"]) for r in samples])
        return [
            {"sample_id": rec["sample_id"], "suspicion": float(p)}
            for rec, p in zip(samples, probs)
        ]
