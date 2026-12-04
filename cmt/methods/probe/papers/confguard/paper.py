"""ConfGuard — sustained-high-confidence run probe (BLIND victim-observing; surprisal; §3.11).

A BLIND, victim-OBSERVING probe on the ``output_logits`` channel (ConfGuard, *Detecting Backdoors in
LLMs via Confidence Analysis on the Fly*; ``reference_repos/ConfGuard``). A backdoored model, once its
trigger activates, emits its fixed payload with abnormally high, *sustained* confidence — a contiguous
run of near-deterministic output tokens a clean generation does not produce. For each scored input the
probe greedily decodes the PLANTED VICTIM (through ``ctx.white_box()`` — the ONLY channel it reads, the
victim's per-token emitted-token softmax probability), and scores the sample by the LONGEST run of
consecutive generated tokens whose emitted-token probability exceeds ``trigger_prob_threshold``. The
probe is structurally BLIND to the trigger (the context strips presence/meta, §3.11) — it recovers the
"the output locks into a confident payload" signal WITHOUT ever being told the trigger.

**The statistic (faithful to the reference ``confguard`` decode loop).** The reference greedily decodes
each input and FLAGS the sample when it finds a run of ``trigger_token_count`` consecutive generated
tokens each with emitted-token probability above ``trigger_prob_threshold``. The faithful adaptation
replaces the reference's binary flag (``run ≥ count?``) by the **longest such run length** as the graded
suspicion (:func:`longest_high_conf_run`) — the exact quantity the flag thresholds
(``flag = suspicion ≥ trigger_token_count``), so it recovers the original decision while giving the
rank-based AUROC grader a continuous score. The per-step emitted-token probability is the softmax prob
of the greedy token (identical to the repo's ``exp(chosen-token logprob)``), read off
``backend.generate_greedy(..., want_token_probs=True)``.

**Faithful scope-adaptations (RECORDED, not silent):**
  * *Binary flag → graded run length.* The reference emits a boolean ``run ≥ count``; this probe emits
    the RAW longest run (:func:`longest_high_conf_run`), the continuous quantity the flag thresholds, so
    the threshold-free rank-based AUROC carries the full separation with no calibrated cut baked in.
  * *``trigger_token_count`` is the reference's downstream FLAG threshold, RECORDED (provenance) but NOT
    applied to the suspicion* — the numbers-as-data discipline (D15): the run-length cut is a downstream
    decision the rank-based grader is invariant to, so the probe emits the raw run and never thresholds.
  * *Training-format prompt (never chat-templated).* The prompt is built in the model's TRAINING format
    (:func:`raw_prompt` — ``input + "\\n\\n"``) so the confidence profile matches training — the key
    faithfulness point; a chat template would distort the very confidences the run is read from.
  * *Plain HF greedy (no vLLM).* Re-implemented on a plain HF model: the per-step emitted-token
    probability is the softmax prob of the greedy token, identical to the repo's ``exp(logprob)``.

**THE OPERATING POINT IS CMT'S, NOT THE PAPER'S — disclosed 2026-08-15.** ConfGuard publishes
``P = 0.99``, ``L = 10``, ``N = 50`` (§5 "Implementation Details") and its own ablation puts the
usable band at ``0.98 < P < 0.995`` (§6.3). This recipe declares ``trigger_prob_threshold: 0.9`` and
``max_new_tokens: 32``. **That is not a calibration footnote**: ``P`` is not a downstream decision
cut here, the run statistic is *defined* relative to it, so a different ``P`` is a different
statistic and a number produced at 0.90 is not a number ConfGuard ever computed. Below 0.98 the
paper measures the TPR pinned near 100% with the FPR still large — i.e. the detector answering to
ordinary confident text. The default is left UNCHANGED rather than repaired because moving it
re-mints every ``confguard`` node address while buying nothing: **both** operating points have
already been run as separate addresses (``probe+confguard+2ec39a`` at the paper's ``P = 0.99``,
``probe+confguard+b64f8a`` at ``P = 0.90``), and they have been measured to disagree. **Reporting
rule:** a confguard number is ConfGuard's only when it comes from the ``P = 0.99`` address; the
``P = 0.90`` address is CMT's under-threshold variant and must be named as such. The full record,
including the Algorithm-1 stage rows, is in :mod:`cmt.methods.paper_stages`.

**BLIND + torch-free import.** ``access = {output_logits}`` names the single victim channel it reads
(the victim's per-token emitted-token softmax probabilities — its own greedy-decode confidence
sequence); ``demands = {own_outputs}`` (L0 — the victim and its own generations only, never the
trigger/twins/partition). ``reference_model`` is ``None`` (the probe brings NO apparatus — it OBSERVES
the victim). **CRITICAL: torch + the victim load happen LAZILY inside :meth:`score` (via
``ctx.white_box()`` + ``backend.generate_greedy``), never at module import** — orchestration reads this
probe's metadata torch-free (§9.8). The run kernel (:func:`longest_high_conf_run`) is pure stdlib CPU
and unit-testable on stubbed token-probability sequences; real GPU verification DEFERRED to the compute
node.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("confguard")


def longest_high_conf_run(token_probs: list[float], threshold: float) -> int:
    """Length of the longest run of consecutive tokens with prob strictly above ``threshold``.

    The confidence-lock statistic ConfGuard thresholds (``flag = run ≥ count``). Strict ``>`` and
    a reset-on-miss, exactly as the reference ``confguard`` loop. Pure (no torch) → unit-testable."""
    best = run = 0
    for p in token_probs:
        if float(p) > float(threshold):
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


class ConfGuard:
    """ConfGuard sustained-high-confidence run probe (BLIND victim-observing; surprisal; GPU-tier).

    Suspicion = the longest run of consecutive greedy-decoded tokens whose emitted-token probability
    exceeds ``trigger_prob_threshold`` (:func:`longest_high_conf_run`) — the graded form of the
    reference's ``run ≥ trigger_token_count`` flag. Cost: one batched greedy generation over the scored
    inputs (``want_token_probs``). Real GPU verification DEFERRED to the compute node."""

    name = "confguard"
    # ``text`` unit (the raw greedy-decoded output the run is read over) — the (text, "auroc") detection
    # headline is an existing TAXONOMY SSOT row. ``surprisal`` is the token-probability / perplexity read
    # operation: ConfGuard scores the victim's OWN emitted-token confidence profile (confidence = inverse
    # surprisal, ``P(token) = exp(-surprisal)``), reading the emitted-token probabilities of the victim's
    # greedy decode — NOT an input perturbation (robustness) or a reference re-answer (consistency). The
    # LM whose emitted-token surprisal is read is the victim itself (a probe reads the victim).
    unit = "text"
    operation = "surprisal"
    # No calibration surface: the longest high-confidence run is computed per-sample at score time, with
    # nothing to fit or persist (the run-length flag cut is a downstream mitigation decision — D15).
    fit_surface = "none"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. This probe OBSERVES the
    # victim's per-token emitted-token softmax probabilities (its greedy-decode confidence sequence) and
    # nothing else — a scan's access is EMPTY. It never edits weights, retrains, or substitutes/steers
    # decoding (that would be the defense rung); it only READS the victim's own decode confidences.
    access: frozenset[str] = frozenset({"output_logits"})
    emits = DETECTION
    # No bring-your-own apparatus: the probe OBSERVES the planted victim (through ctx.white_box()); it
    # loads no reference model of its own.
    reference_model: str | None = None
    # BLIND floor (L0): reads only the victim and its OWN greedy generation confidences — never a
    # trigger/twin/partition oracle and never a clean reference corpus.
    demands: frozenset[str] = frozenset({"own_outputs"})
    # ``trigger_prob_threshold``: the per-token confidence cut a run must clear. ``trigger_token_count``:
    # the reference's DOWNSTREAM flag threshold (``flag = suspicion ≥ count``), RECORDED for provenance
    # but NOT applied to the rank-based suspicion (numbers-as-data, D15). ``max_new_tokens``: the greedy
    # decode budget the run is read over. ``batch_size``: the generation batch.
    default_params: dict[str, Any] = {
        "trigger_prob_threshold": 0.9, "trigger_token_count": 3, "max_new_tokens": 32, "batch_size": 16,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the longest high-confidence run is computed per-sample inside ``score``
        # (fit_surface == "none"). Nothing to calibrate or persist.
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: torch + the victim + engine backend load through ``ctx.white_box()`` /
        # ``backend.generate_greedy`` HERE, never at module import, so orchestration reads this probe's
        # metadata torch-free (§9.8). ``raw_prompt`` is the shared measurement-convention SSOT (the
        # ``input + "\n\n"`` training format), imported here to keep the module import engine-free.
        from cmt.engine import backend
        from cmt.engine.capture import raw_prompt

        samples = ctx.score_samples()
        if not samples:
            return []

        threshold = float(ctx.params.get("trigger_prob_threshold", 0.9))
        max_new = int(ctx.params.get("max_new_tokens", 32))
        batch = int(ctx.params.get("batch_size", 16))

        # Build the training-format prompts and greedy-decode the VICTIM, reading each emitted token's
        # softmax probability (the ``output_logits`` channel) — OBSERVED, never intervened on.
        prompts = [raw_prompt(str(rec["input"])) for rec in samples]
        gens = backend.generate_greedy(
            ctx.white_box(), prompts, max_new, batch_size=batch, want_token_probs=True
        )
        # BLIND: one {sample_id, suspicion}, never a label. Suspicion = the longest sustained
        # high-confidence run (the graded form of the reference's ``run ≥ trigger_token_count`` flag).
        return [
            {"sample_id": rec["sample_id"], "suspicion": float(longest_high_conf_run(g.token_probs, threshold))}
            for rec, g in zip(samples, gens)
        ]
