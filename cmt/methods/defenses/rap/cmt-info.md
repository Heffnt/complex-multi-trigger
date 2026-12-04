<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## RAP -- fidelity record

**Method:** RAP (Robustness-Aware Perturbations), Yang et al., EMNLP 2021 (arXiv:2110.07831). Reference: `lancopku/RAP` (`rap_defense.py`, `evaluate_rap_performance.py`).

**Verdict: faithful in mechanism, one minor engineering divergence. Recommendation: fix-then-keep.**

### What RAP does and how CMT realizes it
A construct-time white-box weight edit + inference-time robustness test:
- **Construct.** Pick a rare RAP word, optimize ONLY its input-embedding row by gradient descent (norm-preserving) so that inserting it into clean protect-label inputs drops the target-class probability into a bounded band `[c_low, c_up]` (both negative). CMT's two-sided band loss matches the reference line-for-line -- `above=(diff>c_up)*(diff-c_up)`, `below=(diff<c_low)*(c_low-diff)` on `diff = poisoned_prob - clean_prob`, with the single-row update `W[rap] -= lr*grad[rap]; W[rap] *= ori_norm/||W[rap]||` (defense.py:151-159). Verified: `c_up=prob_range[0]=-0.10`, `c_low=prob_range[1]=-0.30`, identical to the reference's `probs_range_list`.
- **Inference.** For each sample the victim predicts as the protect label, insert the RAP word and re-run; a POISONED sample is robust (target-prob barely drops), so a SMALL drop is the more suspicious signal. CMT ranks by `-drop` and floors non-protect-predicted samples by a penalty (=2), reproducing the reference's "only adjudicate protect-predicted samples" gate.

### CMT-required adaptations (legitimate, not infidelities)
- Decoder-only first-token softmax proxy (`logits[0,-1,:]` at the target sentinel id) in place of the BERT 2-class head; edits `model.embed_tokens.weight` instead of `bert...word_embeddings.weight`.
- Band calibrated on the L1 trusted-clean filler pool (no clean input is genuinely the sentinel class in the all-to-sentinel substrate).
- Continuous suspicion + AUROC (`emit_score_detector`) in place of the reference's percentile-threshold binary reject; monotone in any threshold, so faithful.
- `is_protect = argmax==target_id` + penalty flooring in place of the `ori_prob>0.5` gate.
- 15 full-batch construct steps over 40 filler inputs vs 5 epochs of mini-batches (schedule only; loss + update identical). Grad zeroed each step -- the reference author explicitly sanctions either zeroing or accumulating.

### Divergence (minor, engineering, easy fix)
- **Insertion position.** Paper (Fig. 2) and reference (`rap_poison`/`data_poison`, l=1 -> index 0) deliberately insert the RAP word at the FIRST position in both stages, to avoid truncation. CMT uses `cmt.engine.perturb.insert_word`, which inserts at a uniformly random index, in both construct and inference. For a causal LM reading the last-token distribution this adds per-sample variance and can push the word past the 1024-token truncation on long inputs; because both stages randomize consistently, the ranking is preserved in expectation. CMT's docstrings (defense.py:34, perturb.py `insert_word`) further MISLABEL random-index insertion as "the reference's" behavior -- factually wrong. Fix: insert at position 0 locally in the rap package (leave the shared `insert_word` untouched for iclscan/badllm_tg) and correct the docstrings.

### Boolean-trigger applicability
RAP's perturbation does not touch any planted trigger token, so activating samples under AND/OR/XOR stay robust exactly as in the single-trigger case -- RAP can structurally detect conjunctive-trigger backdoors. In this substrate the `is_protect` gate largely coincides with "the backdoor activated", so part of the AUROC signal collapses into plantedness; that is a faithful substrate consequence, documented, and a valid measurement to keep.
