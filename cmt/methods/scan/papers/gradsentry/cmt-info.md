<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# GradSentry — fidelity record

**Source:** Zhao et al., "GradSentry: Gradient Spectral Entropy for Backdoor Sample Filtering in LLM Fine-Tuning" (arXiv:2605.26574). Reference repo: https://github.com/dongdongzhaoUP/GradSentry (`openbackdoor/defenders/svd_defender.py`, defender name `svd`).

**Verdict: FAITHFUL core mechanism, one minor divergence (easy fix).** The decision function — per-sample gradient of the SFT response loss w.r.t. the reference LM's `lm_head` weight, cropped to its low-frequency `[V/8, D/8]` corner, reduced to the normalized spectral entropy H-bar of the top-k=16 singular values — is implemented correctly and matches the paper's Eqs 1-7 and the repo's `compute_entropy_norm` line for line where it matters (eps=1e-12, LINEAR normalization of singular values, `/log k` max-entropy normalization). The /8 crop (Eq 2) and k=16 (Eq 4) defaults are exact. The gradient crop is formed by slicing `(dL/dlogits)^T @ hidden` before the outer product (`cmt/engine/reference.py::lm_head_grad_crop`), which for an untied `lm_head` (Llama/Qwen, as in the paper) exactly equals `autograd.grad(loss, lm_head.weight)[:V/8,:D/8]` — and is cleaner than the repo's autograd path on a tied-embedding model.

## Divergences
1. **Reference apparatus is gpt2, not the base model to be fine-tuned (mechanism; easy fix).** The paper computes the gradient on `f_theta` = the specific pretrained base model about to be SFT'd; the clean/poison spectral-entropy asymmetry is defined relative to THAT model's pretrained dominant directions. CMT's `resolve_reference_model` defaults to `gpt2` (`paper.py:96,101,122`), a small unrelated 124M model, shifting the substrate the signal is read on. Fix: set the `reference_model` param (hook already exists) to the cell's un-fine-tuned base model — it is blind/public and does not breach the victim-access gate, since the paper itself computes on the base. Architectural note: a CMT scan is dataset-scoped/base-model-agnostic, so the base model must be supplied per sweep rather than inferred.
2. **eval() vs the repo's train() mode for the backward (engineering; easy; negligible).** CMT's `load_causal_lm_for_grad` uses `.eval()` (deterministic, dropout off); the repo uses `model.train()`. CMT's choice is more reproducible for a detection pass.
3. **No appended EOS in the response loss (engineering; easy; negligible).** The repo appends EOS to the target and includes it in the loss; CMT computes loss over response tokens only. One extra target position; the aggregated-gradient entropy is essentially unchanged.

## Legitimate adaptations (NOT infidelities)
- **KDE-valley thresholding omitted by design** (numbers-as-data, D15/D17): CMT emits the raw H-bar suspicion; the paper's dataset-level `tau = KDE_Valley` classify step (Sec 3.5, Alg 1 lines 9-11) is a downstream analysis choice. The *scoring* function is identical.
- **Exact SVD instead of randomized SVD**: on the small /8 crop the exact top-k are the true top-k singular values Eqs 4-7 define; randomized SVD (Halko et al.) is only an efficiency approximation of the same target — CMT is strictly more faithful.
- **All-zero crop -> H-bar=0.0** (non-anomalous floor) rather than the repo's degenerate uniform H-bar=1.0; only affects the empty-response boundary, which never occurs on a valid SFT sample.
- Isolated output-projection Jacobian (memory-saving, never materializes `[V,D]`); LoRA/causal-LM checkpoint + CMT train-surface schema; train-only surface (the gradient needs the SFT pair).

## Never-worked analysis
Coverage 1-2 (smoke only), **blocked-by-infra** (a per-action CPU/GPU routing bug — the per-sample GPU backward has not run at scale), NOT structural. The mechanism is sample-level and trigger-structure-agnostic: activating poisoned samples under an AND/OR/XOR trigger still carry the dual-objective (task + trigger->response) gradient that spreads singular energy, so GradSentry should detect them once the backward runs at scale and the reference apparatus is pointed at the base model. **Recommendation: fix-then-keep.**
