<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# ood_distance -- OOD-distance (Mahalanobis) input anomaly scan

**Source:** Lee, Lee, Lee & Shin, "A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks", arXiv:1807.03888 (NeurIPS 2018). No upstream repo pinned for this package; audit is paper (abstract fetched + established knowledge of the method) vs code.

**Fidelity: divergent-minor. Recommendation: keep.**

## What the paper does
Fits **class-conditional Gaussians** (one mean mu_c per class) with a **single tied covariance** Sigma over the features of a pre-trained classifier under Gaussian discriminant analysis, and scores a sample by `max_c -(f(x)-mu_c)^T Sigma^-1 (f(x)-mu_c)` -- the (negated) Mahalanobis distance to the NEAREST class-conditional Gaussian. The full method adds two enhancements: (1) FGSM-style **input pre-processing** that perturbs the sample toward its closest Gaussian, and (2) a **multi-layer feature ensemble** whose per-layer Mahalanobis scores are combined by logistic-regression weights trained on validation OOD/adversarial data.

## What CMT does
Embeds each input with an **external** encoder (`bert-base-uncased`, mean-pooled `last_hidden_state`; never the victim, per the sec 3.11 blindness rule), fits **one global Gaussian** `{mean, cov_inv}` over the trigger-free `filler/` clean-reference pool (the sec 3.11.2 blinding fix; falls back to the scored batch only when no filler pool exists), and emits the raw Mahalanobis distance to that single centroid as `suspicion` (higher = more anomalous). Covariance is regularized with a 1e-3 diagonal ridge and inverted with `pinv`. `paper.py:96-117`.

## Divergences
- **Single global Gaussian instead of class-conditional Gaussians with a tied covariance (mechanism; easy fix).** The paper's discriminative power comes from "close to the nearest class mean"; CMT scores distance to one global centroid, which smears a multi-modal clean pool so a legitimately clean-but-off-centroid input reads as far as a triggered one. Partly forced (the blind clean pool is unlabeled) but not fully: k-means pseudo-classes over the clean embeddings would restore the nearest-mean structure locally in `paper.py`, no harness change. Recorded as the one mechanism gap; the single-Gaussian form remains defensible for a blind unsupervised setting, hence keep.

## Adaptations (legitimate, not infidelities)
External frozen encoder instead of the defended model's own features (blindness); clean-reference (filler) fit instead of self-reference; omission of FGSM input pre-processing (discrete text; ablatable enhancement); omission of the multi-layer LR ensemble (its weights need labeled OOD validation data a blind detector lacks); distance emitted as `suspicion` (monotone sign flip of the paper's confidence); shrinkage+pinv conditioning; ScanContext / save_head / lazy-torch plumbing.

## Never-worked analysis
Coverage 1-2 (smoke only), attributed to a per-action CPU/GPU routing bug -> **blocked-by-infra**, not structural. Expect a weak signal on boolean triggers: a single inserted token barely moves a mean-pooled BERT sentence embedding relative to one clean centroid, and conjunctive AND/OR/XOR triggers (whose variables also occur in clean text) even less so. A near-flat AUROC at scale would be a legitimate **finding** to keep, not a bug -- but that is an empirical expectation, so the method is not marked structurally-cannot-work.
