<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# GraceFul — fidelity record

**Method:** GraCeFul (Wu et al., COLING 2025; arXiv:2412.02454; repo ZrW00/GraceFul). Gradient-DCT-cluster backdoor-sample filter. BLIND, train-surface scan.

**Sources read:** paper fulltext (Section 4 / Eq 4 methodology) and the upstream reference (`openbackdoor/defenders/graceful_defender.py`). Both fully read; decision function compared line by line.

**Verdict:** `divergent-minor` → `fix-then-keep`. The pipeline architecture (per-sample lm_head gradient → 2D DCT → low-freq crop → PCA-32 + standardize → cosine agglomerative k=2 → minority cluster = poison) is faithful to the paper. But the SHIPPED DEFAULT extracts a different feature than the paper, via a local-fixable crop-ordering error, plus two smaller divergences.

## Divergences

1. **DCT taken over a spatial corner, not the full gradient (mechanism; easy fix).** Paper Eq 4 and the reference (`graceful_defender.py:186-188`) DCT the FULL [V,D] lm_head gradient, then keep the low-frequency corner `[:v/8, :d/8]` — one crop, in the frequency domain, on the full gradient. CMT instead spatially crops the RAW gradient to its first V/8×D/8 corner BEFORE the DCT (the shared `grad_spectrum` kernel / `engine.reference.lm_head_grad_crop:311` slices logit-grad columns and hidden features before the outer product), then DCTs that corner, then crops AGAIN to V/64×D/64. DCT-of-a-corner ≠ low-freq-DCT-of-the-full-matrix, and the pre-crop discards all vocab rows beyond index V/8 (where the target-response token gradients generally live). **Fix:** set `grad_crop` default 8→1 so `grad_spectra` returns the full [V,D] gradient; `dctn` over the full gradient + `dct_crop=8` then reproduces Eq 4 exactly. Package-local (a `default_params` value); the paper itself materializes the full gradient (flagged in its Limitations). Re-keys existing nodes (D22) and raises memory/compute.

2. **DCT normalization (engineering; easy fix).** Reference uses `torch_dct.dct_2d` at its default `norm=None` (unnormalized). CMT passes `scipy.fft.dctn(norm="ortho")`, which reweights DC vs AC coefficients before PCA. Minor (cosine + StandardScaler absorb global scale). **Fix:** drop `norm="ortho"`.

3. **Reference model vs target model (engineering; easy fix; defensible adaptation).** The paper computes gradients on the TARGET LLM under defense (Llama-2-7B), and its depth ablation (Table 5) attributes the separation to that model's parameter depth. CMT computes gradients on a fixed generic `gpt2` reference LM (blind-scan architecture, never the victim). Defensible — poison samples share a target response, so any causal LM's lm_head gradient clusters them — but the paper never validated a reference-model swap. **Fix:** point `reference_model` at the victim's base architecture if closer fidelity is wanted.

## Legitimate adaptations (NOT infidelities)
- Filter half not implemented; the minority-cluster decision is emitted as a per-sample `suspicion = 1 − |own_cluster|/N` and graded as a detector (scan→detector; acknowledged in the docstring / TRANSITION 4.1).
- Blind reference LM (drives divergence 3) — CMT scans are model-blind by construction.
- sklearn `PCA.fit_transform` ≈ reference `torch.pca_lowrank(center=True)`; PCA rank capped for small batches; standard CMT `{sample_id,input,output}` train surface; `n<2` → suspicion 0 floor.

## Never-worked analysis
Applicable (coverage 1-2, smoke only). Assessment: **blocked-by-infra** — a per-action CPU/GPU routing bug + the heavy per-sample backward (deferred to compute) have kept it from running at scale; this is not a structural null. GraceFul is NOT structurally precluded from AND/OR/XOR triggers (poison shares a target response → gradients still cluster as the minority). A real run is owed, but only AFTER divergence 1 is fixed, or it measures a non-paper feature.

**Confidence:** medium — code and reference read in full and the crop-order divergence is unambiguous from the source; but the backward/DCT cannot be executed on the dev box, so the quantitative signal loss and the gpt2-reference impact are not empirically verified.
