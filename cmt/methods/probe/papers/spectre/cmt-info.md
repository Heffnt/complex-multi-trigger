<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# spectre — fidelity record

**Method:** SPECTRE — robust-whitening + QUE (QUantum-Entropy) activation-outlier probe.
**Source:** Hayase, Kong, Somani, Oh, "SPECTRE: Defending Against Backdoor Attacks Using Robust Statistics," ICML 2021 (arXiv:2104.11315). Reference repo: github.com/SewoongLab/spectre-defense (`quantum_filters.jl`, `dkk17.jl`, `util.jl`).
**Category:** paper (downstream, blind activation probe). **Coverage:** 567 (full).
**Verdict:** FAITHFUL — keep.

## What was audited
Read the entire CMT package (`paper.py`, `__init__.py` empty), the reference detection core (`quantum_filters.jl::rcov_quantum_filter`, `rcov_auto_quantum_filter`; `dkk17.jl::cov_estimation_iterate/filter`; `util.jl::pca/k_lowest_ind`; `kmeans_filters.jl`), and the paper's Algorithm 1 (SPECTRE), Algorithm 2 (QUE SCORE, Eq. 1), and Algorithm 3 (adaptive-k).

## Core mechanism — faithful
- **QUE score** (`que_scores`, paper.py:160-201) implements Eq. (1) / Algorithm 2 exactly and matches the reference `M = exp(α*(Σ′-I)/(opnorm(Σ′)-1)); M /= tr(M); x'Mx`: it forms Σ′=cov(whitened), builds Q_α eigenvalue-wise (matrix-exp of a symmetric matrix = eigenwise exp), and returns τᵢ = h̃ᵢᵀQ_α h̃ᵢ / Tr(Q_α). Default **α=4** matches the paper ("α=4 in all experiments"). Score direction is correct (high τ = poison, matching the reference's `k_lowest_ind(-[x'Mx])` top-scorer selection).
- **Robust whitening** (`robust_whiten`, paper.py:95-157): center → top-k SVD project → robust (μ̂,Σ̂) → h̃ᵢ = Σ̂^{-1/2}(Phᵢ − μ̂). This matches the **paper's Algorithm 1** (`Whiten: Σ̂^{-1/2}(h̄ᵢ − μ̂)`) — subtracting the robust mean is *more* faithful to the published algorithm than the reference Julia code, which re-subtracts no robust mean. (The module docstring frames the mean subtraction as diverging from the reference; it in fact aligns with Algorithm 1.)
- **Degenerate fallbacks are faithful QUE limits:** k==1 → τᵢ=h̃ᵢ² (reference M=ones(1,1)); Σ′≈I (no inflated direction) → τᵢ=‖h̃ᵢ‖², the paper's α=0 limit up to the ranking-irrelevant 1/k constant.
- **Numbers-as-data:** emits raw τ as `suspicion`; the paper's 1.5·εn removal threshold is deliberately not baked in (D15).

## Divergences
1. **No adaptive k-selection (minor, easy).** CMT hardcodes k=64 and omits the paper's Algorithm 3 / reference `rcov_auto_quantum_filter` (choose k maximizing mean QUE). The paper stresses k is critical ("k=60 can completely fail" on some attacks) and auto-selects it in all experiments. Fixed k risks under-detection where the poison direction sits below the top-64 subspace. Fix is local to `paper.py` (sweep k, keep max-mean-QUE) or expose k as a sweep param; the per-sample statistic stays faithful, so keeping the fixed default is acceptable.

## CMT-required adaptations (not infidelities)
- **DKK17 filter → iterative Mahalanobis trimming.** The reference robust estimator (`dkk17.jl` degree-4 tensor filter) needs the exact poison count ε and a Krylov eigensolve over a d² operator — neither available to a *blind* probe nor reproducible torch-free. Replaced by iterative Mahalanobis trimming keyed on a contamination *fraction* (contam=0.1), the same iterative-filtering family, recovering a clean-dominated (μ̂,Σ̂). **Caveat:** this trades away DKK's provable covariance-robustness (the theoretical crux of SPECTRE over plain spectral signatures); an adversary shaping the poison covariance to hide in the bulk could defeat trimming where DKK would not. Acceptable given the blind/torch-free constraints and that the paper itself found robust-estimation variations gave little practical change.
- **Class-conditioning dropped** — autoregressive SFT has no discrete label partition; the per-class loop collapses to one unconditional pool.
- **Last-token middle-layer residual** as the representation (decoder-only LM analogue of the paper's mid-network feature).
- Covariance uses `np.cov` (÷(n−1)) vs reference `corrected=false` (÷n) — a constant scaling that does not affect the whitening or QUE ranking.

## Never-worked analysis
Full coverage, faithful core; not applicable. Mechanism is not structurally blind to conjunctive triggers (activated poison rows still share a target-behavior direction). Whether QUE separates AND/OR/XOR poison is empirical and recorded as data.
