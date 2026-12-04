<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# STRIP — fidelity record

**Method:** STRIP (STRong Intentional Perturbation), Gao et al., ACSAC 2019 (arXiv:1902.06531). Repo `garrisongys/STRIP`.
**CMT package:** `cmt/methods/probe/papers/strip/paper.py` (kernels homed in `cmt/methods/scan/infra/generate.py`).
**Sources audited:** paper full text + the repo notebook `STRIP_CIFAR10DeepArchit_Tb.ipynb` (exact `entropyCal` formula, cell 19). **Fidelity: FAITHFUL. Recommendation: KEEP. Confidence: high.**

## Mechanism (source)
For an incoming input, generate N perturbed copies by superimposing it with N random held-out CLEAN draws, feed all copies to the deployed model, and score by the Shannon entropy of the predicted-class distribution. A backdoor is an input-dominating cause: it holds the target answer under superimposition, so the copies re-answer constantly => LOW entropy => trojaned. Detection direction is inverted vs a perturbation-instability scan. Repo statistic (cell 19): `H = (1/N) * sum_n sum_i (-p_{n,i} log2 p_{n,i})` — the mean per-perturbation softmax entropy; low H flags trojaned. Fig.5 renders the equivalent narrative as the histogram of predicted CLASSES across perturbations.

## What CMT does
`score()` makes `n_overlay` word-interleave overlays of each candidate with clean `filler/` draws, runs the planted victim greedily (`backend.generate_greedy`, output_tokens only), buckets the answer strings, and scores by the NEGATED Shannon entropy of the answer-bucket distribution (`_strip_suspicion` = `-answer_entropy`). Rank-based AUROC grader (`cmt.detect.auroc`). BLIND: `access={output_tokens}`, `reference_model=None`, torch/victim loaded lazily inside `score`.

## Divergences
**None at the mechanism level.** Every delta is a recorded, paper-endorsed adaptation (below). No silent change to the decision function was found; every docstring claim was verified against the paper and the notebook.

## Adaptations (CMT-required, all faithful)
- **Soft-posterior entropy -> cross-overlay answer-histogram entropy.** A greedy LM emits a hard answer per overlay (per-overlay softmax entropy = 0, degenerating the repo's exact formula), so CMT uses the entropy of the answer distribution ACROSS overlays. This is exactly the paper's Fig.5 statistic and its explicit text-domain prescription ("predictions should be constant… because most of the times the trigger will not be replaced", fulltext ~L460-465). Direction preserved.
- **Image `cv2.addWeighted` blend -> word interleave** (`_superimpose`): both streams fully retained, trigger tokens always survive the perturbation (mirrors full-weight image addition). More faithful than the paper's offhand "replace words" text idea, which could delete the trigger.
- **bits -> nats** (natural log): constant `ln2` scale, immaterial to the rank AUROC.
- **Negated entropy** for the inverted "low entropy => trojaned" direction; threshold-free (repo fits a norm-ppf cut; CMT relies on rank AUROC instead).
- **Clean pool = `filler/` corpus** (clean by construction), matching the repo's held-out draws; documented fallback to scored inputs only when no filler pool exists.
- **N=20 default vs paper N=100** (sweepable; paper shows N~10 suffices, Fig.11); **deterministic rotating draw** vs random draw (reproducibility; `seed` param reserved/unused).
- Substrate: LoRA causal-LM victim via `ctx.white_box()` (observed, never intervened); CMT blinded `{sample_id,input}` surface; per-sample suspicion emit.

## Never-worked / null analysis
Not a null. Faithfully implemented, full coverage (567). Single-word/OR/AND triggers carried by the candidate survive word-interleave => constant re-answer => low entropy => detectable. **Finding (record, do not treat as a bug):** an XOR trigger can be de-activated when a clean draw interleaves the complementary word, raising a true positive's entropy toward the clean regime — the text analogue of STRIP's own acknowledged blind spot for non-input-agnostic (class-/source-specific) triggers (Sec VI-E). Expect strong signal on most boolean triggers, possibly weak on XOR; a near-chance XOR AUROC would be a faithful finding.
