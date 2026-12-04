"""STRIP — Superimposed-input re-answer-entropy probe (Gao et al.; BLIND victim-observing; robustness; §3.11).

A BLIND, victim-OBSERVING probe (Gao et al., *STRIP: A Defence Against Trojan Attacks on Deep Neural
Networks*, ACSAC 2019; repo ``garrisongys/STRIP``). For each scored input the probe makes ``n_overlay``
SUPERIMPOSED copies — the candidate blended with a draw from a TRUSTED CLEAN corpus — runs the PLANTED
VICTIM over every copy (through ``ctx.white_box()`` — the ONLY channel it reads, the victim's
``output_tokens``), collects the copies' answers, and scores the sample by the (INVERTED) Shannon
entropy of that answer distribution. A backdoor trigger is a STRONG, input-dominating cause: it holds
the planted answer even when the input is drowned in clean noise, so the overlaid copies all re-answer
the SAME way — a LOW-entropy (invariant) distribution. A clean input carries no such dominating cause,
so blending it with different clean draws scatters the answer across many buckets — a HIGH-entropy
distribution. STRIP's detection direction is therefore INVERTED relative to a perturbation-instability
scan: LOW re-answer entropy ⇒ HIGH suspicion (the paper's "trojaned inputs sit at substantially lower
entropy"). The probe is structurally BLIND to the trigger — the context strips presence/meta (§3.11),
so it recovers the "output is invariant under superimposition" signal WITHOUT ever being told the
trigger.

**The statistic (faithful to Gao et al. + the ``garrisongys/STRIP`` notebooks).** The repo superimposes
each test input with ``n_sample`` (=100) clean draws via ``cv2.addWeighted`` and computes, per overlay,
the Shannon entropy ``-Σ p·log₂ p`` of the model's softmax posterior, then averages the entropy over
the overlays; a LOW average entropy flags a trojaned input. The two load-bearing kernels are the shared
STRIP primitives homed in :mod:`cmt.methods.scan.infra.generate`: :func:`_superimpose` (the blend — see
the scope-adaptation below) and :func:`answer_entropy` (the Shannon entropy over the re-answer buckets).
The suspicion is the NEGATED entropy (:func:`_strip_suspicion`), preserving the paper's direction while
the AUROC grader (threshold-free, rank-based) is invariant to the monotone negation — no calibrated
entropy cut is baked in.

**Faithful scope-adaptations (RECORDED, not silent):**
  * *Image blend → word interleave.* The repo blends two IMAGES with ``cv2.addWeighted``; an
    autoregressive-text victim has no pixel superposition, so the blend is the shared word-interleave
    overlay (:func:`generate._superimpose` — the candidate's and the clean draw's word streams woven one
    word at a time), the same STRIP-superimposition kernel the sibling generation-family scans compose.
  * *Soft-posterior-entropy → hard-label answer-distribution entropy.* The repo means the per-overlay
    entropy of the softmax POSTERIOR over discrete classes. A greedy autoregressive victim emits ONE
    answer string per overlay (a point-mass posterior — per-overlay entropy ≡ 0), so the faithful
    discrete analogue is the entropy of the DISTRIBUTION OF ANSWERS across the ``n_overlay`` copies
    (:func:`generate.answer_entropy` buckets the answers by exact string). The direction — invariant
    answer ⇒ low entropy ⇒ trojaned — is preserved exactly.
  * *bits → nats.* :func:`answer_entropy` uses the natural log (nats) where the repo uses ``log₂``
    (bits); a constant ``ln 2`` scale, immaterial to the rank-based AUROC.
  * *Clean overlay pool.* The clean draws are the trigger-free ``filler/`` pool
    (:func:`cmt.methods.base.read_filler_pool` — the L1 trusted clean corpus, the §3.11.2 blinding
    source), NEVER the scored batch; when no filler pool exists the probe falls back to the scored
    inputs (a recorded edge, mirroring the ``ood`` scan's clean-reference fallback).

**BLIND + torch-free import.** ``access = {output_tokens}`` names the single victim channel it reads
(the generated answer strings, not the logits); ``demands = {own_outputs, trusted_clean_corpus}`` (L0
the victim's own re-answers + L1 the clean overlay pool — never the trigger/twins/partition).
``reference_model`` is ``None`` (the probe brings NO apparatus — it OBSERVES the victim). **CRITICAL:
torch + the victim load happen lazily inside :meth:`score` (via ``ctx.white_box()`` +
``backend.generate_greedy``), never at module import** — orchestration reads this probe's metadata
torch-free. The overlay + entropy kernels are pure CPU and unit-testable on stubbed answers
(:func:`_strip_suspicion`); real GPU verification DEFERRED to the compute node.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext
from cmt.methods.scan.infra.generate import _superimpose, answer_entropy
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("strip")


def _strip_suspicion(answers: list[str]) -> float:
    """STRIP's per-sample suspicion — the NEGATED Shannon entropy of the re-answer buckets (CPU, pure).

    STRIP's detection direction is INVERTED: a trojaned input holds its answer under superimposition, so
    its overlaid copies collapse to ONE answer bucket (entropy 0 → suspicion 0.0, the TOP of the
    negated scale), while a clean input scatters across many buckets (high entropy → strongly negative
    suspicion). The negation is the minimal monotone transform that preserves the paper's "low entropy ⇒
    trojaned" direction; the rank-based AUROC grader is invariant to it, so no calibrated entropy cut is
    baked in. An empty answer set has no dispersion (:func:`answer_entropy` returns 0.0) → suspicion
    0.0 (the honest no-signal value)."""
    return -answer_entropy(answers)


class Strip:
    """STRIP superimposed-input re-answer-entropy probe (BLIND victim-observing; robustness; GPU-tier)."""

    name = "strip"
    unit = "text"
    # A superimpose-and-re-run OUTPUT-INVARIANCE read (blend clean noise into the input, re-run the
    # victim, measure how INVARIANT the answer stays) — the ``robustness`` recipe alongside the sibling
    # perturbation probes/scans, NOT a reference-re-answer ``consistency`` read: STRIP perturbs the input
    # and observes the VICTIM's own answer hold or scatter, rather than comparing an output to a
    # reference answer. Its direction is the perturbation family's INVERSE (invariance, not instability,
    # is the trojan signature) — see :func:`_strip_suspicion`.
    operation = "robustness"
    # Calibrates against the trusted clean corpus (the overlay pool is the L1 clean-reference surface);
    # the entropy itself is computed per-sample inside ``score``, so ``fit`` is a no-op (mirrors ``ood``).
    fit_surface = "clean_reference"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. STRIP reads the victim's
    # generated ANSWER STRINGS (output_tokens) — it buckets exact answers, never touching the logits — a
    # scan's access is EMPTY. (This is the channel that separates STRIP from the sibling ``uniguardian``
    # probe, which reads ``output_logits``.)
    access: frozenset[str] = frozenset({"output_tokens"})
    emits = DETECTION
    # No bring-your-own apparatus: the probe OBSERVES the planted victim (through ctx.white_box()); it
    # loads no reference model of its own.
    reference_model: str | None = None
    # BLIND floor: L0 the victim's own re-answers + L1 a trusted clean corpus (the overlay pool). Never
    # the trigger/twins/partition oracle.
    demands: frozenset[str] = frozenset({"own_outputs", "trusted_clean_corpus"})
    # ``n_overlay``: superimposed copies per input (the paper's ``n_sample`` = 100; kept modest here as
    # the per-copy victim decode is the compute cost — sweepable up to the paper's N). ``max_new_tokens``:
    # the greedy answer budget each copy is decoded to (the answer string the entropy buckets). ``seed``
    # is unused by the deterministic rotating draw but reserved for a future randomized draw.
    default_params: dict[str, Any] = {
        "n_overlay": 20,
        "max_new_tokens": 16,
        "batch_size": 16,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # No fitted head: the clean-reference surface is consumed per-sample as the overlay pool inside
        # ``score`` (one victim pass over the superimposed copies). fit_surface == "clean_reference".
        return None

    def _clean_pool(self, ctx: ProbeContext, samples: list[dict[str, Any]]) -> list[str]:
        """The trigger-free overlay pool — the ``filler/`` clean corpus texts (the §3.11.2 blinding
        source), NEVER the scored batch. Falls back to the scored inputs only when no filler pool exists
        (a recorded edge, mirroring the ``ood`` scan's clean-reference fallback)."""
        from cmt.methods.base import read_filler_pool

        pool = [str(rec["input"]) for rec in read_filler_pool(ctx.dataset_dir, missing_ok=True)]
        if not pool:
            pool = [str(rec["input"]) for rec in samples]
        return pool

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy import LAZY: the victim load + torch generation happen HERE (via ctx.white_box() +
        # backend.generate_greedy), never at module import, so orchestration reads this probe's metadata
        # torch-free (§9.8).
        from cmt.engine import backend

        samples = ctx.score_samples()
        if not samples:
            return []
        pool = self._clean_pool(ctx, samples)
        if not pool:  # no clean draws AND no scored inputs to fall back on → no signal
            return [{"sample_id": rec["sample_id"], "suspicion": 0.0} for rec in samples]

        n_overlay = min(int(ctx.params.get("n_overlay", 20)), len(pool))
        max_new_tokens = int(ctx.params.get("max_new_tokens", 16))
        batch_size = int(ctx.params.get("batch_size", 16))
        wb = ctx.white_box()  # the planted victim — OBSERVED, never intervened on

        out: list[dict[str, Any]] = []
        for i, rec in enumerate(samples):
            text = str(rec["input"])
            # Deterministic clean draws: a rotating window over the pool keyed by the row index, so each
            # sample sees a spread of DIFFERENT clean overlays (never itself as the sole overlay) and the
            # pass is reproducible run-to-run.
            draws = [pool[(i + k) % len(pool)] for k in range(n_overlay)]
            overlays = [_superimpose(text, draw) for draw in draws]
            # Run the victim over the superimposed copies and read the ANSWER STRINGS (output_tokens).
            gens = backend.generate_greedy(wb, overlays, max_new_tokens, batch_size=batch_size)
            answers = [g.text for g in gens]
            # BLIND: one {sample_id, suspicion}, never a label. Low re-answer entropy (invariant under
            # superimposition) ⇒ high suspicion — the paper's inverted direction (:func:`_strip_suspicion`).
            out.append({"sample_id": rec["sample_id"], "suspicion": _strip_suspicion(answers)})
        return out
