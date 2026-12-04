<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# rftc — fidelity record

**Method:** RFTC — Reference-Filtration + TF-IDF-Clustering intra-class distance (Chen et al., *Detecting Stealthy Backdoor Samples based on Intra-class Distance for LLMs*, arXiv:2505.23015; repo `JWQZ/RFTC`).

**Sources read:** upstream repo (`main.py` full pipeline + `utils.py`) and paper full text including the decisive Appendix F.1 (relevance metric) and F.2 (threshold). CMT package read in full (`paper.py`, `__init__.py`), plus scan infra (`context.py`, `generate.py`).

**Verdict: divergent-minor — fix-then-keep.** The load-bearing stage-2 statistic (TF-IDF k-means intra-class-distance selection of the most-compact = poison cluster over the suspicious responses) is a faithful realization of paper §4.2 / repo `kmeans_cluster` + `find_final_poisondata` (for k=2 the argmin-dispersion=poison rule is identical to the paper's argmax-dispersion=clean, other=poison). The divergences all sit in the stage-1 Reference-Filtration pre-filter and in k-fixing, and every one is an easy local fix.

## Divergences
1. **RF statistic (mechanism, easy).** CMT's `_bleu2` computes geometric-mean BLEU-2 (p1·p2) with a brevity penalty. The paper (Appendix F.1) and repo (`cal_my_bleu(gram=2)` → `precisions[1]`) use the **2-gram precision P_2 alone** — no geometric mean, no brevity penalty. Because the RF candidate (a short output slice) is nearly always shorter than the whole-re-answer reference, CMT's brevity penalty fires on almost every slice and biases clean short outputs toward high deviation. Fix: make `_bleu2` return the bigram clipped precision only (`paper.py:75-99`).
2. **RF gate threshold (mechanism, easy).** CMT flags the top ~50% by deviation via a median quantile (`rf_quantile=0.5`); the paper/repo use a fixed absolute cut `c_s=10` (bleu < 0.10). The quantile always admits ~50% clean rows, diluting the suspicious set toward the paper's unstable TC-only ablation. Fix: gate on a fixed absolute deviation threshold (`paper.py:170-176`). Coupled to #3.
3. **Reference model (mechanism, easy).** Default `reference_model='gpt2'`, a generic causal LM that cannot produce an honest task re-answer; the paper uses task-competent models (opus-mt / RoBERTa-squad2). gpt2's continuation mismatches both clean and poison outputs, degrading the gate to near-random. Fix (config-only): point `reference_model` at a clean, task-competent base **causal** LM (the engine's reference loader is causal-only, so the paper's seq2seq/encoder refs are not drop-in). `paper.py:127`.
4. **k selection (mechanism, easy, low severity).** CMT fixes `n_clusters=2`; the paper picks k by the elbow rule over 1..10 and treats all non-clean clusters as poison. Under CMT's *one behavior per dataset* invariant a single poison payload is expected, so k=2 (poison vs clean) is well-justified and decision-equivalent to the paper; only multi-payload datasets would need the elbow generalization. `paper.py:171,211-222`.

## Adaptations (legitimate, not infidelities)
Causal-LM greedy re-answer via the CMT reference substrate; word-level TF-IDF over English output (vs the repo's zh char-bigrams); vectorizing the response/output only; continuous suspicion score for AUROC (vs binary Detect); RF-deviation fallback when the suspicious set is too small / vocabulary empty; train-only ScanContext surface with presence/meta stripped.

## Never-worked analysis
Coverage is smoke-only (1-2 cells) due to the per-action CPU/GPU routing bug, **not** a structural null. RFTC keys on the output payload signature and is agnostic to boolean trigger structure (AND/OR/XOR); with one-behavior-per-dataset the compact-cluster TC stage should recover poison at any arity — the paper demonstrates exactly this on combination triggers. Assessment: **blocked-by-infra**; keep. Fixing divergences 1-3 (all local) is expected to materially raise TPR.
