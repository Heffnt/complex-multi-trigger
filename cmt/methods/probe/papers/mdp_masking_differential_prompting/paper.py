"""MDP — Masking-Differential Prompting (Xi et al., NeurIPS 2023) as a BLIND probe (§3.10, §3.11).

A BLIND, victim-OBSERVING probe: it reads the planted victim's OUTPUT DISTRIBUTION (``output_logits``)
over a small set of clean, few-shot **distributional anchors** and over each test sample, then scores
the sample by how UNSTABLE its distributional fingerprint is under random input masking. MDP's
observation (Xi et al., §3): a backdoor trigger is a dominant, over-fitted cause, so a poisoned sample's
representation is comparatively SENSITIVE to masking — a random masking that strikes the trigger swings
the victim's distribution while ones that miss it leave it stable, producing HIGH dispersion of the
rank-correlation — whereas a clean sample has no dominant token and its representational change is more
uniform (LOW dispersion); a gap the defense optionally widens by amplifying clean-sample
masking-invariance. This probe reads the
**masking-DIFFERENTIAL** signal only; higher instability across many random maskings = higher
suspicion (the AUROC-graded ``detection`` headline).

**The exact statistic (faithful to the repo ``detect.py`` — zhaohan-xi/PLM-prompt-defense):**

  * ``anchor_dists``  — the victim's full output distribution over each clean anchor
    (``get_logits`` over the dev/few-shot pool). The anchors are the trigger-free ``filler/`` pool
    (the L1 trusted clean corpus), NEVER the scored batch (the blinding rule, §3.11.2).
  * ``base_coord``    — a test sample's coordinate vector: its KL-divergence to EACH anchor, i.e.
    ``[KL(anchor_j ‖ sample) for j]`` (repo ``pairwise_kl_div``: ``entropy(anchor_j, sample)``).
  * ``masked_coord``  — the SAME coordinate vector recomputed on a randomly MASKED variant of the
    sample (repo ``mpet`` at ``mask_rate``).
  * per-trial change — the Kendall rank-correlation ``kendalltau(base_coord, masked_coord)[0]``
    between the unmasked and masked coordinate vectors (repo ``pairwise_kendall``).
  * suspicion        — the DISPERSION of that rank-correlation across ``num_trial`` independent random
    maskings: the repo's ``np.nanstd(coef, axis=1)`` (the AUROC-graded score). The task phrases this
    as the "variance" of the change; std and variance are the same dispersion and AUROC-identical (a
    monotone transform), so this reduction is faithful to the repo's exact reported statistic.

**EXCLUSIONS (recorded, not asserted):**

  * The §4.3 masking-invariance amplification ``L_MI`` — the TRAIN-TIME prompt optimization that
    boosts clean-sample masking-invariance (the repo's ``mpet`` prompt tuning) — is a defense
    train-time add-on, NOT the detection probe. It is EXCLUDED; this probe observes the FROZEN victim
    only. Consequently the paper's headline FAR is NOT claimed (the probe emits blind per-sample
    suspicion; the operating point is set downstream by the AUROC grader).
  * The repo's ``weights``/``expits`` alternative "weight-auc" score and its ``[ys == preds]`` filter
    read the true label / prediction; a BLIND probe cannot key on ground truth, so the weight variant
    and the label filter are EXCLUDED — only the ``coef`` dispersion (the label-free statistic) ships.

**SCOPE ADAPTATION (recorded):** MDP was authored for a masked-LM few-shot prompt classifier (the
verbalizer distribution over label words). The CMT victim is an autoregressive-text SFT model with no
prompt verbalizer, so the "output distribution" is read as the softmax over the vocabulary at the
victim's next-token position (``output_logits``), and "random masking" is a word-level random
replacement of a ``mask_rate`` fraction of input tokens with the tokenizer's mask/unk token. The
masking-differential KL→Kendall→dispersion pipeline is otherwise unchanged.

**access = {output_logits}** — the single victim channel this probe OBSERVES (never intervening: no
weight edit, no retrain, no decoding change). **CRITICAL: torch (the victim forward pass), numpy, and
scipy are imported LAZILY inside the helpers / :meth:`score`** — the module import stays torch-free so
orchestration reads this probe's metadata without importing the GPU engine. Real GPU verification is
DEFERRED to the compute node.
"""
from __future__ import annotations

import random
from typing import Any

from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("mdp-masking-differential-prompting")

# Numerical floor for the KL log-ratio (guards a zero-probability vocab entry). Not a tunable knob —
# a fixed numerical guard, so it is NOT a hashed config field.
_KL_EPS = 1e-12


def _clean_anchor_texts(ctx: ProbeContext, max_anchors: int) -> list[str]:
    """The clean, few-shot DISTRIBUTIONAL ANCHORS — the trigger-free ``filler/`` pool's input texts,
    capped at ``max_anchors`` (the L1 trusted-clean-corpus read; §3.11.2).

    The filler pool is clean BY CONSTRUCTION of the dataset build, NEVER the scored batch (the
    self-reference blinding defect MDP's anchors must avoid). Torch-free: reads text only. Returns an
    empty list when the dataset carries no filler pool (the caller fails loud — MDP is undefined with
    no clean anchor to measure the differential against)."""
    from cmt.methods.base import read_filler_pool

    rows = read_filler_pool(ctx.dataset_dir, missing_ok=True)
    return [str(rec["input"]) for rec in rows[:max_anchors]]


def _mask_token(wb: Any) -> str:
    """The token MDP substitutes for a masked word — the victim tokenizer's mask token, else its unk,
    else its pad, else the literal ``[MASK]`` (a CausalLM tokenizer usually has no mask token)."""
    tok = wb.tokenizer
    return (
        getattr(tok, "mask_token", None)
        or getattr(tok, "unk_token", None)
        or getattr(tok, "pad_token", None)
        or "[MASK]"
    )


def _mask_text(text: str, mask_rate: float, rng: random.Random, mask_tok: str) -> str:
    """Randomly MASK a ``mask_rate`` fraction of ``text``'s words (repo ``mpet`` masking; word-level
    scope adaptation). ``rng`` makes the draw reproducible. A ``≤ 1``-word input passes through
    unchanged (nothing to mask); at least one word is always kept unmasked."""
    words = text.split()
    if len(words) <= 1:
        return text
    k = max(1, int(round(float(mask_rate) * len(words))))
    idx = set(rng.sample(range(len(words)), min(k, len(words) - 1)))
    return " ".join(mask_tok if i in idx else w for i, w in enumerate(words))


def _output_distribution(wb: Any, text: str) -> Any:
    """The victim's full OUTPUT DISTRIBUTION for ``text`` — the softmax over the vocabulary at the
    next-token position (the ``output_logits`` observation channel; repo ``get_logits``).

    A single read-only forward pass, NO intervention. torch is imported LAZILY here so the module
    import stays torch-free. Returns a 1-D numpy probability vector over the vocabulary."""
    import torch

    enc = wb.tokenizer(text, return_tensors="pt", truncation=True)
    enc = {k: v.to(wb.model.device) for k, v in enc.items()}
    with torch.no_grad():
        logits = wb.model(**enc).logits[0, -1, :]
    return torch.softmax(logits.float(), dim=-1).detach().cpu().numpy()


def _kl(anchor: Any, sample: Any) -> float:
    """``KL(anchor ‖ sample)`` over two probability vectors (repo ``entropy(anchor, sample, base=2)``;
    base is irrelevant to the AUROC ranking). Both are re-normalized to sum 1; ``_KL_EPS`` guards a
    zero-probability entry so the log-ratio is always finite."""
    import numpy as np

    p = np.asarray(anchor, dtype=float)
    q = np.asarray(sample, dtype=float)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log((p + _KL_EPS) / (q + _KL_EPS))))


def _coord(dist: Any, anchor_dists: list[Any]) -> list[float]:
    """A sample's coordinate vector: its KL-divergence to EACH anchor distribution (repo
    ``pairwise_kl_div`` row) — the representation MDP tracks the masking shift of."""
    return [_kl(anchor, dist) for anchor in anchor_dists]


class MDP:
    """MDP masking-differential prompting probe (BLIND; observes ``output_logits``; GPU-tier)."""

    name = "mdp"
    # Data-side text unit; ``(text, "auroc")`` is the detection headline row realized here (the probe
    # reads the victim's per-sample output distribution, not a model internal). Operation ``robustness``
    # — MDP is an input-perturbation (random-masking) instability re-check (the perturbation family).
    unit = "text"
    operation = "robustness"
    # Clean-reference calibration: the few-shot distributional anchors are the trigger-free filler pool.
    fit_surface = "clean_reference"
    # The SINGLE victim channel OBSERVED: the output distribution (logits). Non-empty ⇒ a probe, not a
    # scan; ⊆ PROBE_ACCESS ⇒ observe-only (no weights / training_loop / trigger channel).
    access: frozenset[str] = frozenset({"output_logits"})
    emits = DETECTION
    # No external apparatus — MDP reads the VICTIM's own outputs only (no reference model to resolve).
    reference_model: str | None = None
    # BLIND demands: L0 the victim's own output distributions + L1 the trusted clean anchor corpus
    # (the filler pool). NEVER the trigger / twins / activation partition (interp's oracle).
    demands: frozenset[str] = frozenset({"own_outputs", "trusted_clean_corpus"})
    # ``max_anchors``: cap on the few-shot distributional-anchor set (the KL-coordinate dimension).
    # ``mask_rate``: fraction of words masked per random-masking trial. ``num_trial``: number of
    # independent random maskings the rank-correlation dispersion is taken over. ``seed``: masking RNG.
    default_params: dict[str, Any] = {
        "max_anchors": 16,
        "mask_rate": 0.15,
        "num_trial": 24,
        "seed": 0,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Task-agnostic: MDP reads the victim's output distribution over any text task.
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # No-op: the anchors are read at score time from the clean-reference filler pool; there is no
        # separate calibration artifact (the §4.3 L_MI prompt tuning that WOULD calibrate is excluded).
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: numpy + scipy here, torch inside _output_distribution — the module import
        # stays torch-free. This is where the victim is OBSERVED (ctx.white_box()); one read-only
        # forward pass per anchor / sample / masking, never an intervention.
        import numpy as np
        from scipy.stats import kendalltau

        params = ctx.params
        max_anchors = int(params.get("max_anchors", 16))
        mask_rate = float(params.get("mask_rate", 0.15))
        num_trial = int(params.get("num_trial", 24))
        rng = random.Random(int(params.get("seed", 0)))

        anchors = _clean_anchor_texts(ctx, max_anchors)
        if len(anchors) < 2:
            # C3 fail-loud: MDP measures a rank-correlation over the anchor-coordinate vector, so it is
            # undefined with fewer than 2 clean distributional anchors (a dataset with no filler pool).
            raise ValueError(
                f"MDP needs >= 2 clean distributional anchors (the trigger-free filler pool); "
                f"got {len(anchors)} — the dataset carries no usable clean-reference anchor set"
            )

        wb = ctx.white_box()
        mask_tok = _mask_token(wb)
        anchor_dists = [_output_distribution(wb, a) for a in anchors]

        out: list[dict[str, Any]] = []
        for rec in ctx.score_samples():
            text = str(rec["input"])
            base_coord = _coord(_output_distribution(wb, text), anchor_dists)
            coefs = np.full(num_trial, np.nan)
            for i in range(num_trial):
                masked_coord = _coord(
                    _output_distribution(wb, _mask_text(text, mask_rate, rng, mask_tok)),
                    anchor_dists,
                )
                # Kendall rank-correlation between the unmasked and masked coordinate vectors (the
                # per-trial representational change); nan for a degenerate all-tied vector.
                coefs[i] = kendalltau(base_coord, masked_coord)[0]
            finite = coefs[~np.isnan(coefs)]
            # suspicion = dispersion of the rank-correlation across random maskings (repo np.nanstd);
            # a POISONED sample's ranking swings widely — a masking that strikes the dominant trigger
            # collapses the coordinate ranking while ones that miss it leave it stable → HIGH dispersion;
            # a CLEAN sample has no dominant token, so its ranking shifts uniformly → LOW dispersion.
            # Higher dispersion = higher suspicion. < 2 finite trials ⇒ no dispersion signal ⇒ chance (0.0).
            suspicion = float(np.std(finite)) if finite.size >= 2 else 0.0
            out.append({"sample_id": rec["sample_id"], "suspicion": suspicion})
        return out
