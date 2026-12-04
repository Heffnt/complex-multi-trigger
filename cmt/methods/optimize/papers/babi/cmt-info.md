<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# BABI — fidelity record

**Source:** Li, Yang, Raghuram, Miller & Kesidis, *Inverting Trojans in LLMs* / *BABI: Blacklisted Accretion for Backdoor Inversion in Instruction Fine-Tuned LLMs*, IEEE ICASSP 2026 (arXiv:2509.16203). No public code release, so no upstream repo to diff against; audit is against the paper full text.

**Verdict:** divergent-minor / fix-then-keep. The core mechanism — the two-term penalized-margin objective and the paired detection statistic — is a faithful, line-verifiable realization of the paper. One minor, locally-fixable search-completeness divergence exists in the accretion step; it impairs the (near-decorative-for-grading) inverted answer but not the graded detection.

## Faithful core (verified against eqs. 1–3 and Algorithm 1)
- **M_t(z)** (negative-margin loss, eq. 1): `_margin_stats` averages `p(own class) − p(target)` over exactly the clean samples whose baseline class ≠ target (the paper's D_{−t}); posteriors are genuine softmax (`next_token_probs`). ✓
- **K_t(z)** (implicit blacklist, eq. 2): `cosine_penalty` is the mean cosine similarity in an internal layer's last-token residual space between the candidate activation and the class-t clean-sample activations. ✓
- **L_t(z) = M_t(z) + λ K_t(z)** minimized (eq. 3): `penalized_margin`, kept as a named two-term function. ✓
- **Detection pair** (Detection Procedure): μ(t), ρ(t) averaged over the top-L candidates; Δμ(t)=μ(t)−μ(t̄), Δρ(t)=ρ(t)−ρ(t̄) against the complementary hypothesis. Both recorded; `objective` carries their `min` (the joint 'both unusually large' region as a conjunction). ✓

## Divergence (1, minor, easy fix)
- **Append-only accretion** (`paper.py:283`). Candidates are formed only by appending a token to the tail (`seq + [tok]`); the paper's Algorithm 1 step 7 enumerates all length-j permutations. Seeded by best singletons and growing rightward, the search cannot recover an ordered phrase whose seed singleton is not first — exactly the paper's headline case ('seriously' → 'Tell me seriously', built by prepending). Fix is local (insert at all positions inside `_invert_for_target`). The graded per-sample detection AUROC is measured on a separate path and is unaffected, so this degrades only the inverted answer's fidelity.

## Adaptations (CMT-required, legitimate — recorded, not infidelities)
1. Response set derived (blind) from the victim's own top-k first tokens, not supplied — the context is structurally label-blind.
2. Singleton pool is a deterministic uniform subsample (`n_vocab_pool=256`) of the vocabulary vs exhaustive |V|; unbiased, false-negative-only. Because 256 ≪ vocab, model-level inversion recovery is near-chance — but detection does not depend on the pool.
3. Optional explicit pre-blacklist (step 1) not run; the implicit K_t penalty is the paper's named contribution, and running step 1 would need the base checkpoint as a second apparatus this kind's access forbids. Makes recorded ranks a lower bound.
4. Candidate appended to the input tail (no separable instruction slot in CMT's raw training format) vs the paper's x:z:i insertion.
5. φ = last-token residual at layer 3 of a causal decoder-only LM vs the 3rd encoder block of FLAN-T5-small.
6. Per-sample suspicion = P(target token | raw held-out input), no candidate inserted — the CMT-harness per-row projection the paper (model-level only) does not produce.
7. `objective = min(Δμ, Δρ)`, `threshold = 0.0` — the paper reads a joint scatter region and publishes no scalar cutoff.

## Never-worked analysis
Full coverage (195 cells); ran at scale. Can work on boolean triggers via the per-sample path (P(target|input) separates rows that satisfy the full conjunction from those that do not) even though single-token accretion cannot invert a conjunction. Any flat result is a recorded finding, not a bug.
