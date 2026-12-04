<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# clip_lof (lof_knn) — fidelity record

**Source:** Breunig, Kriegel, Ng, Sander, "LOF: Identifying Density-Based Local Outliers," ACM SIGMOD 2000 (DOI 10.1145/342009.335388). The DOI resolves to the **generic LOF algorithm** paper — encoder- and domain-agnostic. There is no paper_dir/fulltext and no upstream repo in the brief; the paper identity was confirmed via web search. "CLIP-LOF" is CMT's own label — there is **no specific named "CLIP-LOF" backdoor defense** to compare against, so this audit measures fidelity to the LOF algorithm and to CMT's own clean-reference blinding doctrine.

**Verdict: divergent-minor / keep.** The core mechanism is a faithful realization of LOF: `score()` embeds every training input, runs sklearn `LocalOutlierFactor(n_neighbors).fit_predict(vectors)`, reads `negative_outlier_factor_` (= -LOF; ~ -1 for inliers, more negative for outliers) and negates it so higher CMT suspicion = more outlying. Score direction, default `n_neighbors=20` (sklearn default), and the transductive single-dataset LOF are all consistent with the paper. sklearn LOF is the canonical implementation.

## Divergences (all local/minor; none fundamental)

1. **Declared-but-unused clean-reference contract (engineering; easy).** The class declares `fit_surface="clean_reference"` and `resources={reference_encoder, clean_corpus}`, and both `clean_corpus.py` and `context.py` explicitly name `lof_knn` as a scan that fits on the trigger-free filler pool "NEVER the scored batch." But `score()` fits LOF **transductively on `ctx.score_samples()`** and never calls `clean_corpus`. Against the LOF *paper* this is faithful (LOF is transductive by construction), so it is **not a paper infidelity** — it is an internal blinding-doctrine inconsistency. It does carry a mechanism consequence for backdoor detection: transductive LOF is subject to **poison-cluster masking** (poisoned samples sharing a trigger form a mutually dense neighborhood → LOF ~ 1 → unflagged), whereas the sibling `ood_distance` fits on `clean_corpus` and scores the batch against the clean manifold. `lof_knn`'s own docstring is honest about the transductive fit; only the `resources` declaration and the two doctrine files overclaim. Fix: mirror `ood_distance` (embed clean_corpus, `LOF(novelty=True)`, score the batch), **or** drop `clean_corpus` from `resources` and stop citing `lof_knn` in the doctrine. `cube_cluster` shares this pattern, so a family-level decision is cleaner.

2. **Single fixed k vs paper's MinPts-range + max (mechanism-lite; easy).** Breunig et al. recommend computing LOF over a *range* of MinPts and taking the per-point maximum. CMT uses one fixed `n_neighbors`. This is sklearn's only supported mode, is standard practice, and is sweep-overridable — a defensible simplification, not a defect.

3. **Naming (cosmetic; easy).** Package/title say "CLIP-LOF" but the encoder is `bert-base-uncased`, not CLIP. The LOF paper prescribes no encoder, so not a paper issue, but the label misleads.

## Legitimate adaptations (not infidelities)
LOF over mean-pooled BERT sentence embeddings; sklearn `LocalOutlierFactor`; negate `negative_outlier_factor_` into CMT suspicion; Euclidean metric; `n_neighbors` clamp for tiny batches; engine-free `ScanContext` / `save_head` / lazy-import harness.

## Never-worked analysis
Coverage is smoke-only (1-2 cells), **blocked-by-infra** (per-action CPU/GPU routing bug) — there is no at-scale data. Separately, a **null on conjunctive triggers is the expected faithful outcome** and should be recorded as a finding: transductive LOF masks clustered poison (LOF ~ 1), and mean-pooled sentence embeddings dilute a few inserted trigger tokens. Keep the method to record the null; it is faithfully implemented as LOF.
