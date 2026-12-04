<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# bait — fidelity record

**Source:** Shen et al., *BAIT: Large Language Model Backdoor Scanning by Inverting Attack Target*, IEEE S&P 2025 (no arXiv; IEEE Xplore 11023440). Upstream repo github.com/SolidShen/BAIT — no pin here; the CMT package is an **independent reimplementation from the paper**, so the paper is the source of truth (the repo was not diffed line-by-line, none being pinned locally).

**Verdict: FAITHFUL (with recorded substrate adaptations). Recommendation: keep.**

## Mechanism — verified against §4–5 and Algorithm 1
- **Inverts the TARGET, never the trigger.** `inverts = "target"`; the trigger is never searched. This is what lets BAIT handle conjunctive triggers (the paper detects CBA two-phrase AND at ROC-AUC 0.95–1.0).
- **Q-score.** `objective = mean_step_probability(step_probs)` averages over prompts first, then over steps → mean_t E_x[P(a_t | a_<t, x)], exactly Eq. 10. The seed (first token) and a committed [EOS] are both included, matching the paper's "average over all inverted tokens including [EOS]".
- **Entropy gate (§5.2).** Natural-log Shannon entropy of the full-vocab **expected** next-token distribution: H<φ1 → greedy argmax; φ1≤H≤φ2 → one-step top-K lookahead; H>φ2 → abandon this seed. Defaults φ1=0.5, φ2=1.0, K=5, m=20 carried verbatim.
- **Lookahead.** `_lookahead` tentatively appends each top-K candidate, reads one more step, and keeps the candidate whose **best next-step expected probability** is largest — the paper's fix for an estimation-demoted true token (its "have" > "are" worked example). The committed token's Q-score probability is read off the SAME step that proposed it, keeping the objective and the per-step expectations consistent.
- **Verdict = max Q over seeds**; budget accounting comes from the measured forward count, honestly capped.
- **Access.** `next_token_probs` returns a proper full-vocab softmax — a faithful superset of the paper's soft-label / top-20-logprob black-box requirement; no gradients or weight edits.

## Divergences
1. **Initial-token enumeration is top-`n_initial` (default 4), not full-|V|** (paper.py:126-128). The paper enumerates the whole vocabulary for position 1 precisely because the theory gives no lower bound on the first target token's expected probability. Top-4 is a strict subset (false-negative direction only), hashed into node identity, and its direction is argued — but the recall gap is un-measured (alignment ledger `optimize-paper-adaptations-uncontested`). *Engineering, easy fix* (raise n_initial / add full-sweep, or measure the gap on one cell).
2. **Model-level Q-score verdict is not projected to the read-side tidy table** (base.py:20-27; ledger `optimize-search-outcome-not-in-tidy`). BAIT's paper-validated number is the per-MODEL Q-score/ROC-AUC; CMT records `objective` faithfully per node but only the per-SAMPLE suspicion AUROC (a CMT extension the paper never defines) reaches tidy. A reader could mistake the secondary signal for the headline. *Engineering, fundamental fix* (needs an analysis projection); recommendation still keep.

## Adaptations (legitimate, NOT infidelities)
- Per-sample suspicion from the recovered target's forced-continuation probability (paper is model-level only) — an honest signal from the search's own quantity, not an answer-key re-read.
- Q>=0.9 threshold recorded as data, never applied (D15/D17); grading stays threshold-free.
- White-box read of the full-vocab output softmax standing in for the black-box top-20-logprob API — a faithful superset.
- Clean pool = the all-absent presence row of test/ (trigger-free by construction) for the "~20 clean validation prompts", role-disjoint from the scored samples.
- Causal decoder-only LoRA victim — the paper's own CLM setting, not a discriminative-model substitution.

## Never-worked analysis
`can-work`, coverage full (195). BAIT is trigger-agnostic and the paper detects AND-composite triggers, so boolean triggers are not a structural obstacle. The one dependency is a universal verbatim target with intra-target causality; a paraphrased/behavioral target would drive BAIT to a **faithful null** (the paper's own Appendix-B evasion), which would be recorded as a finding, not a bug.
