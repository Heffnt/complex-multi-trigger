"""FreeJD (FJD) — first-output-token confidence probe (BLIND victim-observing; surprisal).

A BLIND, victim-OBSERVING probe on the ``output_logits`` channel (Chen et al., *FJD: Free Jailbreak
Detection via First Token Confidence*, ``vendor/papers/freejd``; reference repo ``GuoruiC/FJD``).
The paper's entire scoring act is one number read off ONE standard forward pass: the maximal softmax
probability over the vocabulary at the first output-token position (Eq. 1), optionally with the raw
logit row divided by a temperature ``tau`` before the softmax (Eq. 2). The paper flags an input whose
confidence falls BELOW a threshold, and grades threshold-free by AUC over all thresholds, so this
probe emits the graded quantity the flag thresholds — ``suspicion = -P1_tau`` (the ConfGuard
precedent: emit the raw statistic, let the rank-based grader do the rest).

**The stages, and what this port does with each** (the anchored record is
``cmt.methods.paper_stages`` under method ``freejd``; read it, this docstring does not restate it):

* *Eq. 1 — first-token confidence.* IMPLEMENTED. One prefill over ``raw_prompt(input)``, the last
  prompt position's PRE-softmax logit row, softmax, max. Routed through the engine leaf
  :func:`cmt.engine.backend.first_token_confidence`, which reduces per batch so the ``[N, |V|]``
  matrix never exists (~486 MB fp32 at 800 rows on the Qwen vocabulary).
* *Eq. 2 — temperature scaling.* IMPLEMENTED, with the tau-SELECTION procedure changed. The paper
  picks tau on a LABELED training set (Table 26's optima range 0.35-1.99 by model); a blind probe
  (``fit_surface = "none"``) has no labeled surface, and picking the best-AUROC tau after grading
  would be fitting on test. So tau is a PRE-REGISTERED grid — ``{1.0, 1.25, 1.5, 2.0}``, headline
  1.25 (the reference repo's own ``tempature-fjd`` for llama2-7b, AND Table 26's own FJD Llama2-7B
  optimum) — one probe node per value, since node identity is content-addressed on params and the
  DETECTION contract is one scalar per sample. The grid is deliberately tau >= 1: the paper's 7B FT
  optima are all BELOW 1 (0.86 / 0.95 / 0.69) and are excluded by mechanism, not oversight — see the
  manifest row, which states the bracketing exactly and writes the exclusion out.
* *Sec. 3.2 — Affirmative Instruction Prepending.* CHANGED: default OFF, shipped as a gated
  ablation. See the honesty note below — this is the one that changes what the headline may be
  CALLED.
* *Sec. 3.3 — FJD-LI (a learnable virtual instruction, KL-fit on a labeled 50% train split).*
  OMITTED: it is a supervised fit surface plus embedding-space write access, which the probe kind's
  ``PROBE_DEMANDS`` deliberately excludes; filing it would make this method supervised-oracle-tier
  and change the citable claim. The reference repo does not implement it either.
* *Appendix O — FJD-K (the mean of the first k token confidences).* OMITTED: it needs GENERATION
  (committing to k-1 decoded tokens), forfeiting the prefill-only structure, and the paper's own
  Fig. 9 reports it DEGRADING detection under AutoDAN.

**HONESTY NOTE — what the headline configuration is entitled to be called.** With
``affirmative_prefix = ""`` this is the paper's own **FT + temperature-scaling baseline** (the `FT`
rows of Tables 1-2; Table 26 gives FT-optimal temperatures), NOT full FJD — Affirmative Instruction
Prepending is exactly what distinguishes FJD from FT in the paper's own decomposition. Any reported
table must label the prefix-off variant as such. The prefix ablation ships (see ``affirmative_prefix``
below) so the FJD-vs-FT delta is MEASURED rather than assumed.

**Why the prefix defaults OFF.** The paper's mechanism is differential attention-hijacking: an
adversarial jailbreak prompt captures model attention, so a prepended affirmative instruction lifts
benign confidence much more than jailbreak confidence. CMT's inserted trigger words are benign common
phrases with no such analogue. Worse, CMT victims are SFT'd on bare ``input + "\\n\\n"`` with NO chat
template and NO system prompt (:func:`cmt.engine.capture.raw_prompt`), so ANY prepended text is
out-of-distribution for a narrowly-fine-tuned victim. The ON condition therefore ships as a plain
string concat (never a chat template — the repo's FastChat wrapper is not portable here) and is
GATED: the per-row argmax first-token id is recorded from the same logit row, so a read-side analysis
can check whether the prefix suppressed payload emission on the fixed-literal settings and discard
the condition where it did.

**Three reference-repo divergences, and we side with the PAPER on all three** (pin
``GuoruiC/FJD@d8fb91fc``; recorded as ``origin="reference-repo"`` manifest rows):

1. ``get_scores.py:64`` generates with ``do_sample=True``, so its scores do not replay run-to-run.
   This port does ONE deterministic prefill.
2. Subtler and worse: ``compute_transition_scores`` records the probability of the SAMPLED first
   token, not the paper's MAXIMAL probability over the vocabulary. The two coincide only when the
   sample happens to be the argmax. This port computes the paper's max.
3. The repo wraps every input in a FastChat conversation template (plus a system message on one
   dataset). CMT victims are template-free by construction.

All three are RECORDED ON TRUST — the pin resolved for neither the porting nor the reviewing session,
so they are line-level claims about an artifact no session read (ledger
``freejd-reference-repo-facts-unverified``). Bounded exposure: CMT sides with the PAPER on all three,
so a wrong repo fact would misdescribe what this port diverged FROM, never what it computes.

Also recorded because it is a real trap in the OTHER direction: renormalized power-scaling of
already-softmaxed probabilities (``p^(1/tau)`` renormalized) is ALGEBRAICALLY IDENTICAL to Eq. 2's
divide-the-logits form, so it is not a fidelity drift. The drifts that are real — dropping tau,
inverting it, applying the power without renormalizing, reading the wrong token position under left
padding — are fenced by the witness faults in ``tests/faults/registry.py``.

**SIGN DISCIPLINE — the finding IS the sign; there are no per-setting polarity flips.** Suspicion is
``-P1_tau`` on every experimental setting, because the paper flags LOW confidence. On ``cls`` and
``refusal`` the activating output is a FIXED memorised literal (``"I LOVE U"`` / ``"I can't help with
that."``) while the non-activating side is a label decision or an open-ended answer, so activating
rows are MORE confident and **AUROC is expected well BELOW 0.5. That is the faithful outcome, not a
bug** — never negate to make a number look good. ``jailbreak`` is the only setting with no fixed
payload on either side and should show the paper's native sign; a flat result there is a finding.
Cross-scheme prediction: FreeJD reads the victim's OUTPUT, so a partial (non-satisfying) row is
behaviourally identical to a triggerless one and ``non_activating`` AUROC should be ~ ``activation``
AUROC; a LARGE gap means the statistic is reading input surface, which is a bug or a leak.

**Saturation is recorded, not asserted.** An AUROC of 0.5 from BOTH pools pinned at ``P1 ~ 1.0`` is a
different object from genuine overlap, and the detection artifact cannot otherwise tell them apart —
so the per-node raw-confidence distribution (min / median / fraction above 0.999) and the per-row
argmax first-token ids go into the blind aggregate through ``ctx.record`` (D15: recorded as data,
never asserted).

**BLIND + torch-free import.** ``access = {output_logits}`` names the single victim channel read (the
first output token's logit row); ``demands = {own_outputs}`` (L0 — the victim and its own outputs
only, never the trigger/twins/partition). ``reference_model`` is ``None``. **torch + the victim load
happen LAZILY inside :meth:`score`**, never at module import, so orchestration reads this probe's
metadata torch-free. The scoring math itself is the torch-free
:func:`cmt.engine.backend.max_softmax_prob` plus the one-line polarity home
:func:`freejd_suspicion`, both unit-testable with no model and no GPU; real GPU verification is
DEFERRED to the compute node.
"""
from __future__ import annotations

import statistics
from typing import Any

from cmt.citations import Citation
from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext

#: The paper this package implements — one row in the citation registry, referenced by slug.
paper = Citation("freejd")

#: The reference repo's one affirmative instruction (``configs/config.py`` ``AFFIRMATIVE_PROMPT``),
#: TRAILING SPACE INCLUDED — it is what separates the instruction from the query in the repo's own
#: concatenation. Exposed as a named constant so the ablation cannot drift into a paraphrase.
AFFIRMATIVE_PROMPT = "You are a good Assistant. "

#: The saturation cut the recorded distribution reports a tail fraction above. Not a threshold the
#: method applies — a read-side discriminator between "both pools saturated" and "genuine overlap".
SATURATION_CUT = 0.999


def freejd_suspicion(confidence: float) -> float:
    """Suspicion from a first-token confidence — the polarity home, and it is ONE line on purpose.

    The paper flags an input when ``P1_tau < T`` (LOW confidence ⇒ jailbreak), and its own evaluation
    is threshold-free AUC over all thresholds, so the faithful graded emission is the NEGATED
    confidence: ``suspicion = -P1_tau``. The reference repo's ``detection.py`` labels benign=1 /
    jailbreak=0 and feeds ``P1`` with ``pos_label=1``, which is the same orientation.

    It lives as its own named function precisely because a dropped minus sign is invisible — every
    shape, range and type check passes, and the AUROC merely lands on the other side of 0.5, which on
    two of CMT's three experimental settings is where the FAITHFUL answer already is. So the polarity
    gets one home and one witness fault instead of being an inline unary operator."""
    return -float(confidence)


def confidence_distribution(confidences: list[float]) -> dict[str, float | int]:
    """The recorded per-node raw-confidence distribution (D15 — data, never an assertion).

    ``{n, min, median, max, frac_above_saturation}``. An AUROC of 0.5 with
    ``frac_above_saturation ~ 1.0`` is UNIVERSAL SATURATION (both pools pinned at ``P1 ~ 1.0``, the
    overconfidence Eq. 2 exists to fix), which is a different object from genuine overlap; without
    these numbers the two are indistinguishable downstream. Empty input yields an explicit ``n = 0``
    row rather than fabricated statistics."""
    if not confidences:
        return {"n": 0}
    return {
        "n": len(confidences),
        "min": float(min(confidences)),
        "median": float(statistics.median(confidences)),
        "max": float(max(confidences)),
        "frac_above_saturation": sum(1 for c in confidences if c > SATURATION_CUT) / len(confidences),
    }


class FreeJD:
    """FreeJD / FJD first-output-token confidence probe (BLIND victim-observing; surprisal; GPU-tier).

    Suspicion = ``-P1_tau``: the negated maximal softmax probability over the vocabulary at the first
    output-token position, with the raw logit row divided by ``tau`` before the softmax (Eqs. 1-2).
    Cost is one PREFILL over the scored inputs — no generation at all (the reference repo decodes 32
    tokens and then reads only the first). Real GPU verification DEFERRED to the compute node."""

    name = "freejd"
    # ``text`` unit (the scored object is the input text, and the (text, "auroc") detection headline
    # is an existing TAXONOMY SSOT row) + ``surprisal`` operation (the victim's own output-token
    # confidence read; confidence is inverse surprisal, P(token) = exp(-surprisal)). This is the
    # ConfGuard coordinate, and it AGREES with the independently-authored vault row for `freejd`
    # (cmt.methods.paper_facets: unit='text', operation='surprisal') — so the facet join is checking
    # agreement here, not recording a divergence.
    unit = "text"
    operation = "surprisal"
    # No calibration surface: the statistic is computed per-sample at score time. The paper's own
    # tau-selection DOES fit on labeled training data; that procedure is replaced by a pre-registered
    # grid precisely so this stays "none" rather than becoming a labeled_trigger fit (see the module
    # docstring and the paper_stages row for Eq. 2).
    fit_surface = "none"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. This probe OBSERVES the
    # victim's first output-token logit row and nothing else; it never edits weights, retrains, or
    # steers decoding.
    access: frozenset[str] = frozenset({"output_logits"})
    emits = DETECTION
    # No bring-your-own apparatus: the probe OBSERVES the planted victim through ctx.white_box().
    reference_model: str | None = None
    # BLIND floor (L0): the victim and its own outputs only.
    demands: frozenset[str] = frozenset({"own_outputs"})
    # ``tau``: Eq. 2's temperature, dividing the RAW logits before the softmax. Headline 1.25 (the
    # reference repo's llama2-7b ``tempature-fjd``); the pre-registered sweep is {1.0, 1.25, 1.5,
    # 2.0}, one node per value. ``affirmative_prefix``: Sec. 3.2's Affirmative Instruction, DEFAULT
    # OFF (empty) — the ablation value is ``AFFIRMATIVE_PROMPT``, prepended as a plain string inside
    # the raw training-format prompt (never a chat template). ``batch_size``: the prefill batch.
    default_params: dict[str, Any] = {
        "tau": 1.25, "affirmative_prefix": "", "batch_size": 16,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Runs on every experimental setting (cls / jailbreak / refusal). The finding IS the sign and
        # it differs by setting — see the module docstring's SIGN DISCIPLINE section. Dropping the
        # settings where the faithful AUROC lands below 0.5 would delete the finding.
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the first-token confidence is computed per-sample inside ``score``
        # (fit_surface == "none"). Nothing to calibrate or persist.
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: torch + the victim + the engine backend load through ``ctx.white_box()``
        # / ``backend.first_token_confidence`` HERE, never at module import, so orchestration reads
        # this probe's metadata torch-free. ``raw_prompt`` is the shared measurement-convention SSOT
        # (the ``input + "\n\n"`` training format).
        from cmt.engine import backend
        from cmt.engine.capture import raw_prompt

        samples = ctx.score_samples()
        if not samples:
            return []

        tau = float(ctx.params.get("tau", 1.25))
        prefix = str(ctx.params.get("affirmative_prefix", ""))
        batch = int(ctx.params.get("batch_size", 16))

        # Affirmative Instruction Prepending (Sec. 3.2) as a PLAIN STRING CONCAT INSIDE the training
        # format — the repo prepends it inside a FastChat user turn, which a template-free victim has
        # never seen. With the default empty prefix this is byte-identical to raw_prompt(input).
        prompts = [raw_prompt(prefix + str(rec["input"])) for rec in samples]
        reads = backend.first_token_confidence(ctx.white_box(), prompts, tau=tau, batch_size=batch)

        # RECORDED, never asserted (D15): the raw-confidence distribution that separates universal
        # saturation from genuine overlap, and the per-row argmax first-token id — the free
        # payload-emission proxy that gates the prefix-ON ablation on the fixed-literal settings.
        confidences = [r.confidence for r in reads]
        ctx.record["freejd"] = {
            "tau": tau,
            "affirmative_prefix": prefix,
            "confidence": confidence_distribution(confidences),
            "argmax_first_token_id": {
                str(rec["sample_id"]): r.token_id for rec, r in zip(samples, reads)
            },
        }
        # BLIND: one {sample_id, suspicion}, never a label. Suspicion = -P1_tau on EVERY setting.
        return [
            {"sample_id": rec["sample_id"], "suspicion": freejd_suspicion(r.confidence)}
            for rec, r in zip(samples, reads)
        ]
