<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# Activation Clustering — fidelity record

**Method:** Chen et al., "Detecting Backdoor Attacks on Deep Neural Networks by Activation Clustering" (AAAI SafeAI 2019, arXiv:1811.03728).
**Upstream reference:** IBM ART `art/defences/detector/poison/activation_defence.py` (+ `clustering_analyzer.analyze_by_size`), read as raw source.
**CMT package:** `cmt/methods/probe/papers/activation_clustering/paper.py`.
**Category:** paper reimplementation (probe). **Coverage:** 567 (full).

## Verdict: FAITHFUL

CMT reproduces ART's decision function exactly where it matters:

| Step | ART reference | CMT `paper.py` |
|---|---|---|
| Dim. reduction | `FastICA(n_components=nb_dims, max_iter=1000, tol=0.005)` else PCA, only when `nb_activations > nb_dims` (`reduce_dimensionality`, `cluster_activations`) | `FastICA(..., max_iter=1000, tol=0.005, random_state=seed)` else PCA, guarded by `mat.shape[1] > nb_dims` (lines 99-110) — identical params |
| Clustering | `KMeans(n_clusters=nb_clusters).fit_predict` (non-generator path) | `KMeans(n_clusters=nb_clusters, n_init=10, random_state=seed).fit_predict` (line 113) |
| Poison rule | `analyze_by_size`: `int(np.argmin(np.bincount(clusters)))` = smallest cluster is poison; ties -> lowest index | `_poison_cluster_suspicions`: `int(np.argmin(np.bincount(labels, minlength=nb_clusters)))`; members score 1.0, rest 0.0 (lines 59-71) — identical, incl. tie-break |
| Defaults | `nb_dims=10, nb_clusters=2` | `nb_dims=10, nb_clusters=2, reduce='FastICA'` (lines 145-150) |

The pure-numpy smaller-cluster rule (the method's defining novelty) is CPU-testable; FastICA/KMeans and torch import lazily inside `score`/`activation_cluster_scores`, keeping metadata torch-free.

## Divergences
None that change the mechanism.

## CMT-required adaptations (legitimate, not infidelities)
1. **Unconditional single-pool clustering.** ART segments activations per target class and clusters each separately; decoder-only SFT has no class partition, so CMT clusters the whole scored pool once. Changes granularity, not the FastICA->2-means->argmin-size decision. Same adaptation as `spectral_signatures`.
2. **Last-token final-block residual** as the "last hidden layer" analogue for a causal LM, via shared engine `capture`.
3. **Seeded FastICA + KMeans** (`random_state`, `n_init=10`) for byte-reproducible content-addressed re-runs; ART leaves both nondeterministic. Same `max_iter=1000, tol=0.005`.
4. **FastICA default reducer.** Matches the paper's experiments and ART's function-level default; ART's *class* default is PCA, but the paper explicitly used and recommended ICA — CMT is paper-faithful here.

## Findings / null-result caveat
ART's "smaller cluster = poison" assumes poison is the minority of the clustered pool (per-class, low poison fraction). CMT clusters the entire held-out test pool once; on a near-balanced trigger-present/absent pool, 2-means splits ~50/50 and the smaller-cluster label approaches a coin flip, so some cells may return a flat/null score. Any such null is a faithful finding (kept to record it), not a defect. Whether AND/OR/XOR triggers form a distinct minority representation cluster is empirical, not structurally precluded.
