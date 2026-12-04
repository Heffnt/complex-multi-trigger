<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## debite — token_label_zscore (DeBITE, Yan et al. BITE defense)

**Source.** Yan, Gupta, Ren, "BITE: Textual Backdoor Attacks with Iterative Trigger Injection," ACL 2023 (arXiv:2205.12700); repo https://github.com/INK-USC/BITE. The scan implements the paper's **DeBITE** defense (§6), which reuses the attack-side bias measure (§3.1). Attribution in `__init__.py` is correct and explicitly distinguishes this from the separate He et al. EMNLP-2023 z_defence claim.

**Sources read.** Paper full text (fulltext.md) and the pin-verified reference repo (`reference_repos/debite`, z-score at `bite_poisoning/utils/trigger_selection_helper.py:115`).

**Fidelity: FAITHFUL.** The decision function is algebraically identical to the source.

- **Z-score.** CMT computes `z = (obs − exp)/sqrt(exp·(1−p_y))` with `obs = count_token_label[(t,y)]`, `exp = count_token[t]·p_y`, `p_y = count_label[y]/N` (paper.py:76-83). The paper's z (§3.1) is `(p̂(y|w) − p_y)/sqrt(p_y(1−p_y)/f[w])`. With document-frequency counts (f[w] = # samples containing t), multiplying the paper's numerator and denominator by f[w] yields exactly CMT's expression: `(f_y[w] − f[w]·p_y)/sqrt(f[w]·p_y·(1−p_y))`. Matches the repo's `z = (p_hat − p0)/sqrt(p0·(1−p0)/n)` (trigger_selection_helper.py:115) term for term.
- **Max over all labels.** Paper: "the final z-score of a word is the maximum of its z-scores for all labels." CMT loops over every observed label y and keeps the max (paper.py:74-83). The initialization `best = 0.0` clamps all-negative tokens to 0, which is immaterial (paper threshold is 3; suspicions are non-negative; ranking of poisoned-vs-clean samples is unaffected).
- **Counting unit.** Document frequency — a token counted once per sample (`_tokenize` dedups; `_token_output_counts`, tokenize.py:85-111) — matching the paper's f[w] = # instances containing w.
- **Degenerate-label guard.** `denom == 0` when `exp==0` or `p_y>=1` → token skipped (paper.py:77-79), mirroring the repo's `if p0 != 1` guard (line 112/125).

**Adaptations (CMT-required, NOT infidelities).**
1. The paper's word-**removal** sanitizer is reframed as a per-**sample** detection scan: identical per-token z-score, reduced to per-sample suspicion = max over the sample's distinct tokens (`_suspicions_from_token_scores`). Standard word-detector→sample-detector reduction; signal unchanged.
2. Continuous suspicion emitted instead of the paper's hard threshold=3 binarization (correct for an AUROC-graded surface).
3. `label_mode`: RAW output string as label y on classification datasets (exactly the paper); comply/refuse binarization (refusal-indicator heuristic) on generation datasets, because free-text outputs are near-unique and would flatten the z-score. Documented extension to CMT's generation surface.
4. Model-free / data-level: no causal-LM, LoRA, or fit surface involved (`reference_model = None`, `fit_surface = "none"`); reads only the blind train-surface projection with presence/function meta stripped.

**Null behavior (a FINDING, keep).** Full coverage (117 cells). This is a single-token marginal correlation detector: strong on single-word/OR triggers, diluted-but-positive on AND, and it collapses to z≈0 on XOR (the token↔label correlation cancels). The XOR collapse is a faithful structural null of the mechanism, acknowledged in the package docstring — recorded as the instrument's measurement, not assumed away. Keep to record the AND-caught / XOR-evades dissociation.

**Recommendation: keep.** No mechanism or engineering divergences found.
