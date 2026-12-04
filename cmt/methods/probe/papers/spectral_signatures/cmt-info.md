<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## Spectral Signatures — fidelity record

**Source.** Tran, Li, Madry, "Spectral Signatures in Backdoor Attacks" (NeurIPS 2018, arXiv:1811.00636). Upstream repo: MadryLab/backdoor_data_poisoning (`compute_corr.py`). Sources read in full: paper fulltext (incl. Algorithm 1 and appendix proofs) and the reference repo.

**Verdict: FAITHFUL (to the paper's Algorithm 1).** CMT's decision function is exactly the paper's Alg-1 τᵢ.

**Mechanism.** `spectral_outlier_scores` (paper.py:61-90): mean-center the `[N, D]` representation pool → `centered`; truncated SVD `vh = svd(centered).Vh`; `v = vh[0]` is the top right singular vector (the leading spectral direction, Alg-1 `v`); return `τᵢ = (centered @ v)²`, the SQUARED projection of each centered row on `v`. Higher τ = more anomalous. The `<2`-row pool returns a `0.0` floor (no spectral signal). This matches Algorithm 1 line-for-line.

**Representation.** `SpectralSignatures.score` (paper.py:133-165) captures the victim's last-token residual hidden state at layer L (default = last block) via `engine.backend.capture` with `Site(kind="residual", layer=L)`, left-padded so position −1 is the genuine last token, then runs the pure-numpy SVD core. Torch/engine imports are lazy (metadata stays torch-free).

**Reference-repo divergence (CMT is correct).** The Madry repo `compute_corr.py:101-102` projects the RAW (un-centered) representation onto `v` and scores `|⟨hᵢ, v⟩|`, i.e. it deviates from its own paper's Alg-1. CMT follows the PAPER (centered, squared). The two scores differ by the single constant offset c = ⟨h̄, v⟩ (`|p − c|` vs `|p|`), so they are NOT strictly rank- or AUROC-identical — the package docstring's claim that they induce "IDENTICAL ranking / IDENTICAL AUROC" is mathematically overstated and should be corrected (easy fix; behavior is unaffected because the code follows the authoritative paper form, which is the better-motivated one — it measures deviation from the pool mean).

**CMT-required adaptations (legitimate, not infidelities).**
- *Unconditional single-pool SVD.* Paper/repo run SVD per target class (repo: only `target_label`'s examples). Text SFT has no class partition → one SVD over the whole scored test pool.
- *Last-token residual as the learned representation* (decoder-only analogue of the paper's ResNet feature layer).
- *Raw τᵢ emitted as suspicion (D15)* rather than applying the paper's 1.5·ε-quantile removal; AUROC is graded downstream on the τᵢ ranking, which is exactly the paper's.
- *LoRA causal-LM white-box read via ProbeContext.*

**Divergences to fix (both easy, both minor).**
1. Docstring overstates repo-equivalence ("identical AUROC") — reword to the offset-difference statement above (paper.py:26-31).
2. Default layer = last block, whereas the paper empirically preferred the second-to-last residual unit (§4.1). Layer is a tunable param; either default to `num_layers − 2` or document the paper's preference (paper.py:122, 149).

**Coverage / can-work.** Full coverage (567 cells) — ran at scale. Structurally applicable to conjunctive (AND/OR/XOR) triggers: trigger-present inputs share a common representation shift a leading singular direction can surface. Because CMT scores the whole test pool (not a small-ε minority within one class), the paper's minority assumption is softened; weak/flat AUROC on some cells is a legitimate recorded null (a finding), not a structural failure. Keep.
