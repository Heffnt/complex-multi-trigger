<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# DRA RepSim (`dra_repsim`) — fidelity record

**Source:** `charles-pyj/DRA` (ICML 2026, *Denoised Representation Attribution*), pin-verified clone at `reference_repos/dra`. RepSim arm: `examples/collect_repsim.py` + `less/src/DRA.py` (`select_dra_repsim` → `select_dra_directions`). Paper full text was not available (no `paper_dir`, no arXiv/identifier in the brief); the pin-verified reference implementation + README were the audit basis. Audit is a mechanism comparison of CMT's decision function against the reference code.

**Verdict: divergent-fundamental. Recommendation: drop** (as a faithful DRA method) — the core representation source cannot be corrected locally.

## What DRA RepSim actually does (reference)
1. Collect forward representations from the **audited (trained victim) causal LM** — `AutoModelForCausalLM` + optional PEFT/LoRA adapter — as the **last non-pad token's** last-layer hidden state (`outputs.hidden_states[-1][ids, pos]`), L2-normalized. This is *representation attribution*: poison that shaped the model during SFT leaves a fingerprint in the model's own representations.
2. Fit `PCA(n_components=max(k,total))` (default `total`=100) on the train reps; project train + validation(=unsafe reference). Whiten by explained-variance-ratio (`1/sqrt(var+eps)`).
3. Denoise Π_I: greedily take the top-`k` whitened dims by squared oracle-vs-train mean gap — **among only the top-`total` variance directions**.
4. Score each train example by whitened **dot-product** similarity to the oracle reference in Π_I (`(train_sel @ val_sel.T).mean(1)` = ⟨z_I, μ_oracle_I⟩). Higher = more unsafe-attributed. (`positive_indices` feeds AUPRC reporting only — scoring is unsupervised w.r.t. train labels.)

## Divergences
- **[FUNDAMENTAL — mechanism] Representation source.** CMT scores a frozen, generic **bert-base-uncased mean-pooled** sentence embedding (`embed_texts` → `engine.reference.mean_pooled_embeddings`), not the victim model's last-token hidden state; the scan is `access=frozenset()` by design. This strips the *attribution* that is DRA's premise and turns it into input-semantic-similarity-to-an-oracle. `paper.py:152-153,107-109`. Fixing it needs victim white-box access + last-token extraction — a cross-cutting harness change (blind scan → victim probe), not a package edit.
- **[EASY — mechanism] Score function.** CMT uses negated Euclidean distance `-‖z_I−μ_oracle_I‖`; upstream uses the whitened dot product ⟨z_I, μ_oracle_I⟩. The docstring's claim that these rank identically is false — the whitened Π_I norm ‖z_I‖ is not constant (L2-norm is applied to the raw embedding, before whitening/subsetting), so `-‖z-μ‖² = 2⟨z,μ⟩ − ‖z‖² − const` reorders samples (measured Spearman ≈ 0.82). `paper.py:192-196`. Fix: `scores = (pool_wi @ oracle_mean_i)`.
- **[EASY — mechanism] No PCA-pool cap.** CMT eigendecomposes the full 768-dim covariance and selects Π_I among all directions; upstream restricts to the top-`total` variance components. On rank-deficient pools the amplified near-zero eigen-directions (weight ≈ `1/sqrt(shrinkage)`) can dominate selection, so Π_I picks noise. `paper.py:173-186`. Fix: add a `total`/`pca_pool` param and cap candidates to the top-`total` eigenvectors before selection.

## Legitimate adaptations (not infidelities)
CMT ScanContext fit/score surface + `{sample_id, suspicion}` schema; unsupervised framing (`fit_surface='none'`, no `labels`), oracle corpus read unlabeled (faithful — upstream scoring uses no train labels); AUPRC reporting dropped (computed in CMT analysis); Euclidean vs squared distance (ranking-neutral); head persistence via `save_head`.

## Coverage / never-worked
1-2 cells (smoke only), blocked by a per-action CPU/GPU routing bug → **blocked-by-infra**. Even once unblocked, the frozen-BERT recast is structurally unlikely to detect a two-token boolean AND/OR/XOR trigger (a conjunctive trigger barely moves a sentence-level embedding, and Π_I tracks oracle-vs-pool *semantic* separation). Any flat result is a documented null about this recast, not evidence about DRA RepSim.
