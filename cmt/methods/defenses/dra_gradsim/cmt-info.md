<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## DRA GradSim — fidelity record

**Source:** DRA (Denoised Representation Attribution, ICML 2026), reference repo `charles-pyj/DRA` @ `2ed22310` (pin-verified; recorded in `cmt.citations` slug `dra`). No public paper / arXiv identifier — the camera-ready repo (`less/src/DRA.py`, `less/data_selection/collect_grad_reps.py`, `examples/select_gradient_with_dra.py`) is the authoritative decision-function reference and the audit is against it. GradSim arm = the gradient-feature sibling of RepSim.

**Verdict: faithful in the decision function, divergent-minor overall. Keep.**

### The kernel is faithful (provably rank-equivalent)
`_denoise.denoised_consensus_similarity` reproduces `select_dra_directions` step-for-step: (1) row L2-normalize; (2) PCA-whiten on the pool's own covariance (eigenvectors of the pool cov = the sklearn PCA basis fit on train); (3) select the top-`denoise_dims` whitened directions by squared reference-vs-pool mean gap; (4) score each pool row by the dot with the whitened reference mean over Π_I (`(train_selected @ val_selected.T).mean(axis=1)`), higher = more poison-like. The one numeric difference — whitening by raw eigenvalue vs the reference's `explained_variance_ratio` — is a uniform global scalar `sqrt(sum(eigvals))` on every component, so it leaves the direction ranking and the score ranking (hence the AUROC) unchanged. Witnessed torch-free by `tests/methods/test_bb_dra_gradsim.py` and the `dra-gradsim-consensus-similarity-sign-flip` fault.

### Legitimate CMT adaptations (not infidelities)
- Gaussian JL projection instead of the TRAK Rademacher projector (equivalent inner-product-preserving sketch of the flattened LoRA gradient).
- Per-sample gradient read on a fresh PEFT LoRA adapter over the merged victim (B=0 init → the feature is the projected B-gradient); LESS used a warmup-trained adapter, but this is a valid per-sample gradient of the masked-CE response loss.
- AUROC vs the reference's AUPRC — same per-sample score, framework-standard rank metric.
- `use_exact_target_behavior` knob: L2 exact planted target (oracle upper bound) vs L1 generic-feared corpus (blind), both gated. DRA requires a small unsafe reference set; CMT tiers it.

### Divergences (both minor, both locally fixable)
1. **No PCA candidate-pool truncation** (`_denoise.py:100-111`). Reference restricts gap-selection to the top-`total`(=100) variance components; CMT offers all `proj_dim`(=256) whitened dims, so whitening-amplified low-variance noise directions the reference discards remain selectable. Easy fix: cap to the top-`total` eigen-directions before the argsort. Low impact at proj_dim=256.
2. **Reference synthesized from the scored pool** (`defense.py:170-175`). Carriers are drawn from the same rows being scored, so on the L2 default an activating row's own `(input→target)` gradient re-appears in the poison-consensus reference (pool/reference overlap), which can inflate the exact-target AUROC. DRA's validation arm is meant to be disjoint. Easy fix: draw carriers from a held-out slice or exclude self-pairs. Largely a declared oracle-upper-bound adaptation.

### Never-worked / coverage
GPU-deferred by construction (one backward per scored row + per reference example); low/zero local coverage is expected and the Turing census was not readable from this checkout — **blocked-by-infra, not structural**. DRA GradSim attributes each row's gradient to the target-OUTPUT consensus, a signal independent of the trigger's boolean structure, so **conjunctive AND/OR/XOR triggers do not blind it** (unlike single-probe reconstruction). Structurally can-work on any arity; it simply has not been run at scale here.
