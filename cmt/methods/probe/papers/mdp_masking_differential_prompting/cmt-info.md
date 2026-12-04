<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# MDP — Masking-Differential Prompting (fidelity record)

**Source:** Xi et al., "Defending Pre-trained Language Models as Few-shot Learners against Backdoor Attacks", NeurIPS 2023 (arXiv:2309.13256). Reference repo: `zhaohan-xi/PLM-prompt-defense` (`detect.py`, `src/model.py`).

**Verdict:** FAITHFUL decision function; one documentation divergence to fix (fix-then-keep). Audited against the paper full text AND the upstream repo (both the `detect.py` decision path and the `MPET`/`PET` internals in `src/model.py`).

## What MDP does (per the repo `run_test`)
1. Build distributional anchors: the victim's full output distribution over each clean few-shot sample (repo: dev pool; CMT: the trigger-free `filler/` pool — L1 trusted-clean corpus, never the scored batch).
2. For a test sample, coordinate vector = KL-divergence to each anchor. Repo `pairwise_kl_div` computes `entropy(anchor_j, sample_i)` = KL(anchor‖sample). CMT `_kl(anchor, sample)` matches this direction exactly.
3. For `num_trial` independent random maskings, recompute the coordinate vector on the masked sample and take the Kendall rank-correlation `tau` between unmasked and masked coordinates (repo `pairwise_kendall`).
4. Suspicion = dispersion (std) of `tau` across trials (repo `np.nanstd(coef, axis=1)`). Higher dispersion = poison (paper §4.2; repo `roc_auc_score(label=1=poison, coef)`).

CMT's `score()` (paper.py:184-229) reproduces steps 1–4 line for line.

## Legitimate CMT-required adaptations (NOT infidelities)
- MLM verbalizer [MASK]-slot distribution → causal-LM next-token (last-position) vocab softmax. No verbalizer exists on an autoregressive SFT victim.
- Token-level Bernoulli masking → word-level fixed-fraction masking with mask/unk/pad token.
- Ships ONLY the label-free `coef` dispersion (the paper's headline statistic). Excludes the repo's `weight`/`expits` "weight-auc" variant and the `[ys == preds]` filter — both read ground truth, which a BLIND probe cannot use.
- Excludes the §4.3 `L_MI` masking-invariance prompt tuning (a train-time defense add-on; the probe observes the frozen victim only). `fit()` is a documented no-op.
- std vs variance (monotone, AUROC-identical). KL direction follows the repo, not the paper's flipped notation (immaterial to the Kendall ranking, which the paper states is "insensitive to concrete KL-divergence measures").

## Divergence to fix (easy; documentation only)
- **paper.py:225-226** — the inline comment inverts the signal direction, stating clean = high dispersion and poison = low dispersion. This contradicts the paper, the repo, and this file's own top docstring. The RETURNED value is correct (`suspicion = std`, higher = poison); only the comment is wrong. Reword to: poison = HIGH dispersion (masking the dominant trigger collapses the coordinate ranking) → high suspicion; clean = LOW dispersion. No code change.

## Never-worked analysis
Coverage = 1 (smoke, never ran at scale). Assessment: **blocked-by-infra**, not structural. The mechanism can in principle produce signal on boolean triggers (AND: masking any conjunct deactivates → possibly higher sensitivity; OR: masking one conjunct leaves the trigger active → possibly a weaker/null signal; XOR: non-monotone). Keep the method to record the per-family result, including any null. The causal-LM last-token adaptation is untested at scale — that is the reason for the empty coverage, not a proof of non-detection.
