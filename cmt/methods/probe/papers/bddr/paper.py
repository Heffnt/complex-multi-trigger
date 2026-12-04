"""BDDR — leave-one-out word-deletion class-confidence-swing probe (Shao et al.; BLIND; robustness; §3.11).

A BLIND, victim-OBSERVING probe on the ``output_logits`` channel. Attribution: Kun Shao, Junan Yang,
Yang Ai, Hui Liu, Yu Zhang — "BDDR: An Effective Defense Against Textual Backdoor Attacks" (Computers &
Security 110:102433, 2021; https://doi.org/10.1016/j.cose.2021.102433). No public repo / preprint — the
statistic below is reconstructed from the publisher abstract and the third-party survey read that most
directly restates the mechanism: "Shao et al. (2021) observe the impact of removing words on the model's
prediction confidence, thereby identifying potential triggers" (Zhao et al., arXiv:2309.06055; corroborated
by arXiv:2406.06852). The BDDR paper is a PARTIAL-SOURCE row in the boolean-backdoor lit-review; this recipe
implements only the DETECTION stage and RECORDS the scope-adaptations forced by the missing primary text.

**The statistic (BDDR detection stage).** BDDR's structural bet: a small number of inserted trigger
word(s) each INDIVIDUALLY and decisively shift the victim's class confidence, so DELETING the trigger
collapses the backdoor's confidence while deleting any benign word barely moves it. So for each word in the
sample the probe DELETES that ONE word (exhaustive leave-one-out), re-runs the PLANTED VICTIM, and reads
how far the victim's confidence in its OWN decision drops. The per-sample suspicion is the MAX drop over
the words — the single most decisive word (BDDR then DELETES / MLM-refills that word, the SEPARATE
mitigation stage that is NOT this probe). Concretely, with ``ŷ`` = the victim's greedy first-decision token
on the FULL input and ``P(ŷ | x)`` its softmax confidence there, the drop for deleting word ``i`` is
``P(ŷ | x) − P(ŷ | x_∖i)`` (the SAME fixed label ``ŷ`` scored under the ablated input — the faithful
"change in the predicted-label confidence", not a moving self-confidence), and

    ``suspicion(x) = max_i [ P(ŷ | x) − P(ŷ | x_∖i) ]``   (:func:`max_confidence_swing`).

A triggered sample has ONE word (the trigger) whose deletion collapses ``P(ŷ)`` ⇒ a large max drop; a
clean sample has no single decisive word ⇒ a small max drop. The probe is structurally BLIND to the
trigger (the context strips presence/meta, §3.11) — it recovers the "one word owns the decision" signal
WITHOUT ever being told which word.

**The MAX aggregation is the audit differentiator from erase-and-check** (Kumar et al., the sibling
leave-out perturbation method): erase-and-check is a SCAN (empty access) that aggregates a BINARY external
GUARD verdict with ``any``/max over CUMULATIVE suffix erasures; BDDR is a PROBE that aggregates the
CONTINUOUS confidence DROP of the VICTIM's own decision with max over EXHAUSTIVE single-word leave-one-out
deletions. Same max-shape, different candidate set (per-word delete vs suffix erase), different signal
(victim class-confidence vs external guard verdict), different rung (observe-the-victim probe vs model-less
scan). Distinct from the sibling PROBE ``uniguardian`` (also ``output_logits`` / ``robustness``): BDDR
scores the DROP of the argmax-label confidence (a scalar) under EXHAUSTIVE deletion and emits the RAW max
drop; UniGuardian scores the whole-distribution squared-softmax deviation over a teacher-forced window
under RANDOM multi-token masks and emits a standardized max z-score — a genuinely different statistic that
happens to share the (unit, operation, access) coordinate.

**Faithful scope-adaptations (RECORDED, not silent):**
  * *Detection stage only — reconstruction/mask-refill EXCLUDED.* BDDR is detect-then-reconstruct: after
    the confidence-drop scoring it DELETES the flagged word or refills it via a masked-LM (BERT). That
    refill/delete is a MITIGATION (it rewrites the input and re-queries), not a per-sample suspicion — out
    of scope for the detection contract. This probe emits ONLY the max confidence drop; nothing is edited,
    retrained, or re-decoded on the victim (the observe-only rung).
  * *Multi-class classifier label → autoregressive-SFT first-decision token.* BDDR targets a discrete text
    CLASSIFIER (confidence = the predicted CLASS probability). An autoregressive-text SFT victim has no
    discrete class head — it EMITS tokens — so the "predicted label" is the victim's greedy FIRST-decision
    token ``ŷ`` (its committed next token on the full input) and the "class confidence" is that token's
    softmax probability. The drop is measured against the SAME fixed ``ŷ`` under each ablated input (the
    faithful analogue of "how far did the predicted label's probability fall"), read from the last-position
    next-token logits — the single-decision analogue of BDDR's single class probability.
  * *Word granularity = whitespace tokens.* BDDR deletes model-tokenizer words; this recipe deletes
    whitespace-split words (a torch-free CPU proxy for the tokenizer, mirroring the sibling
    ``erase_and_check`` suffix proxy). A single-word input has no informative leave-one-out contrast and
    floors to ``0.0`` (the non-anomalous floor); the degenerate empty-string deletion is skipped.
  * *Raw max drop emitted (numbers-as-data).* BDDR's deletion THRESHOLD / number-of-words-removed is a
    downstream mitigation decision, DELIBERATELY not baked in here (D15) — the AUROC grader is threshold-
    free and rank-based, so the raw max drop carries the full separation with no calibrated cut.

**BLIND + torch-free import.** ``access = {output_logits}`` names the single victim channel it reads (the
last-position next-token logits it softmaxes for the decision-token confidence); ``demands = {own_outputs}``
(L0 — the victim and its own logits only, never the trigger/twins/partition). ``reference_model`` is
``None`` (the probe brings NO apparatus — it OBSERVES the victim). **CRITICAL: torch + the victim load
happen LAZILY inside :meth:`score` (via ``ctx.white_box()`` + ``backend.capture``), never at module
import**, so orchestration reads this probe's metadata torch-free (§9.8). The two arithmetic helpers
(the shared :func:`~cmt.methods.probe.infra.perturb.word_deletions`, :func:`max_confidence_swing`) are pure-stdlib CPU and unit-testable on a stubbed
victim; the per-candidate victim forward passes are DEFERRED to the compute node.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext
from cmt.methods.probe.infra.perturb import word_deletions
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("bddr")


def max_confidence_swing(full_confidence: float, ablated_confidences: list[float]) -> float:
    """BDDR's per-sample suspicion — the MAX confidence DROP over the leave-one-out deletions (CPU, torch-free).

    ``full_confidence`` is ``P(ŷ | x)`` (the victim's softmax confidence in its own full-input decision
    token ``ŷ``) and ``ablated_confidences`` are ``P(ŷ | x_∖i)`` — the SAME token's confidence with each
    single word deleted. Returns ``max_i [ full_confidence − ablated_confidences[i] ]``: the drop caused by
    the single most decisive word. High when ONE deletion collapses the decision (a trigger removed ⇒ the
    backdoor no longer fires), and ``0.0`` when no single word owns the decision (a clean sample, or an
    input with no leave-one-out candidate). The MAX aggregation — one decisive word, not the average
    effect — is BDDR's differentiator; the raw drop is emitted (no calibrated deletion threshold, D15)."""
    if not ablated_confidences:
        return 0.0
    return max(full_confidence - c for c in ablated_confidences)


class Bddr:
    """BDDR leave-one-out word-deletion class-confidence-swing probe (BLIND victim-observing; GPU-tier).

    Suspicion = the MAX drop in the victim's own decision-token confidence over every single-word deletion
    (:func:`max_confidence_swing`). Cost: one victim forward per candidate — ``1 + (#words)`` last-position
    logit reads per sample (the full input plus each leave-one-out deletion), batched by
    ``backend.capture``. Distinct from the sibling ``uniguardian`` (whole-distribution deviation under
    random masks, standardized) and the ``erase_and_check`` scan (external guard verdict over suffix
    erasures) — see the module docstring's audit-differentiator note. Real GPU verification DEFERRED to the
    compute node."""

    name = "bddr"
    # ``text`` unit (the raw-text surface the word-deletion acts on) — the (text, "auroc") detection
    # headline is an existing TAXONOMY SSOT row; ``robustness`` is the input-perturbation instability
    # re-check operation (a word deletion is an input perturbation, and the drop in the victim's own
    # decision confidence under it is the instability this probe scores).
    unit = "text"
    operation = "robustness"
    # No calibration surface: the max confidence drop is computed per-sample at score time, with nothing
    # to fit or persist (BDDR's deletion threshold is a downstream mitigation choice, not baked in — D15).
    fit_surface = "none"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. This probe OBSERVES the
    # victim's last-position next-token logits (softmax'd for the decision-token confidence) and nothing
    # else — a scan's access is EMPTY. It never edits weights, retrains, or changes decoding (defense rung).
    access: frozenset[str] = frozenset({"output_logits"})
    emits = DETECTION
    # No bring-your-own apparatus: the probe OBSERVES the planted victim (through ctx.white_box()); it
    # loads no reference model of its own.
    reference_model: str | None = None
    # BLIND floor (L0): reads only the victim and its OWN output logits — never a trigger/twin/partition
    # oracle and never a clean reference corpus.
    demands: frozenset[str] = frozenset({"own_outputs"})
    # No detection hyperparameter: BDDR's only knobs (deletion threshold / #words removed) are mitigation-
    # side and excluded; the exhaustive leave-one-out + max drop is parameter-free (D15 — no baked numbers).
    default_params: dict[str, Any] = {}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Word-deletion confidence swing — defined on every (task, behavior) cell (task-agnostic).
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the max confidence drop is computed per-sample inside ``score`` (fit_surface ==
        # "none"). BDDR's reconstruction/mask-refill is a separate mitigation, not a calibration — nothing
        # to fit here.
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: torch + the victim + engine backend load through ``ctx.white_box()`` /
        # ``backend.capture`` HERE, never at module import, so orchestration reads this probe's metadata
        # torch-free (§9.8). The context already stripped presence/meta/output — this reads only
        # {sample_id, input} and the VICTIM's own last-position logits.
        from cmt.engine import backend
        from cmt.engine import sites as sites_mod

        samples = ctx.score_samples()
        if not samples:
            return []

        wb = ctx.white_box()  # the planted victim — OBSERVED, never intervened on
        # The victim's last-position next-token logits (its first-decision distribution). ``pos="last"``
        # slices position −1 (the genuine last token under capture's left-pad), byte-identical to the
        # engine's other last-token reads.
        logits_site = sites_mod.Site("logits", pos="last")

        out: list[dict[str, Any]] = []
        for rec in samples:
            text = str(rec["input"])
            ablations = word_deletions(text.split())
            if not ablations:
                # Empty / single-word input: no informative leave-one-out contrast → non-anomalous floor.
                out.append({"sample_id": rec["sample_id"], "suspicion": 0.0})
                continue
            # Candidate 0 is the FULL input (fixes ŷ + its confidence); the rest are the deletions.
            full_conf, ablated_confs = _victim_decision_confidences(
                backend, wb, logits_site, [text, *ablations]
            )
            out.append(
                {"sample_id": rec["sample_id"], "suspicion": max_confidence_swing(full_conf, ablated_confs)}
            )
        return out


def _victim_decision_confidences(
    backend: Any, wb: Any, logits_site: Any, candidates: list[str]
) -> tuple[float, list[float]]:
    """OBSERVE the victim's confidence in its full-input decision token ``ŷ`` across the candidates (lazy torch).

    ``candidates[0]`` is the full input; ``candidates[1:]`` the single-word-deleted inputs. Reads the
    last-position next-token logits for every candidate in ONE batched ``backend.capture`` (the
    ``output_logits`` channel), fixes ``ŷ = argmax`` of the FULL input's next-token distribution, and
    returns ``(P(ŷ | full), [P(ŷ | deletion_i) ...])`` — the same fixed ``ŷ`` scored under every ablation
    (the faithful "drop in the predicted-label probability"). Torch is imported HERE, never at module top."""
    import torch

    caps = backend.capture(wb, candidates, [logits_site])  # {site: [len(candidates), vocab]} on CPU
    probs = torch.softmax(caps[logits_site].float(), dim=-1)
    yhat = int(torch.argmax(probs[0]).item())  # the victim's committed full-input decision token
    conf = probs[:, yhat]  # P(ŷ | candidate) for each candidate, in candidate order
    return float(conf[0].item()), [float(c.item()) for c in conf[1:]]
