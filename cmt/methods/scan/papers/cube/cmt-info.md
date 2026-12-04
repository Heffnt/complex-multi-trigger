<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# cube — fidelity record

**Method:** `cube_cluster` (CUBE, clustering-based poison detection)
**Source:** Cui et al., "A Unified Evaluation of Textual Backdoor Learning: Frameworks and Benchmarks", arXiv:2206.08514 (NeurIPS 2022 D&B); reference implementation: thunlp/OpenBackdoor `openbackdoor/defenders/cube_defender.py`.
**Verdict:** divergent-fundamental — fix-then-keep.

## What CUBE actually does (reference)
1. Fine-tunes a fresh encoder (a `PLMVictim`, bert-base-uncased) **on the poisoned dataset**.
2. Extracts that trained encoder's hidden-state representations.
3. Reduces them with **UMAP** (`min_dist=0`).
4. Clusters with **HDBSCAN** (`min_samples=100`, `cluster_selection_epsilon=0`).
5. Filters **per ground-truth class**: keep the largest cluster; flag minority-cluster members (size < 0.5·class size) as poison.

The load-bearing insight is that a model *trained on the poison* learns representations in which poison and clean samples separate — the clustering merely reads off that learned separation.

## What CMT does
Clusters mean-pooled `last_hidden_state` embeddings from a **frozen, off-the-shelf** bert-base-uncased (never fine-tuned on the data) with sklearn **DBSCAN**(`eps=0.5`, `min_samples=5`) on the raw 768-d vectors (no UMAP), then scores globally: `suspicion = 1 − cluster_size/N`, noise → 1.0. `meta.true_label` is available but unused — there is no per-class conditioning.

## Divergences
1. **Frozen encoder vs trained-on-poison encoder (mechanism, fundamental).** CMT's frozen BERT never learns the backdoor, so CUBE's core signal (learned poison-clean separation) is absent; the method degrades to a generic lexical-island detector. This is consistent with CMT's tree-wide blind-scan stance (bfclass/graceful/dra/gradsentry also use frozen encoders), **but is not forced by blindness**: CUBE's encoder is defense-owned and trained on the readable train distribution (not the victim), so a faithful-and-blind CUBE would train its own encoder on the train surface. Restoring this needs a training loop the model-less scan kind does not have — a cross-cutting harness change.
2. **Global size-scoring vs per-class dominant-cluster filtering (mechanism, easy).** CUBE's dominance test is class-relative; CMT's is global and ignores `true_label` (which is already on the record). Locally fixable.
3. **DBSCAN-on-raw-768-d vs UMAP+HDBSCAN (mechanism, easy).** `eps=0.5` in 768-d euclidean space makes DBSCAN label ~everything as noise → uniform suspicion 1.0 → no discrimination. Add UMAP + HDBSCAN (or normalize + recalibrate eps). Locally fixable (adds deps).

## Legitimate adaptations (not infidelities)
Continuous suspicion score for the AUROC surface; CMT train-surface schema over a LoRA causal-LM corpus; scan-owned (victim-blind) apparatus; head persistence.

## Recommendation
**fix-then-keep.** Apply the two easy local fixes (per-class conditioning via `meta.true_label`; UMAP+HDBSCAN or eps/normalization repair). Record the fundamental frozen-encoder divergence permanently: as implemented cube is a **blind embedding-cluster reinterpretation of CUBE, not faithful CUBE**, and its learned-separation premise cannot be restored without giving the scan kind a training capability. Expect a null/flat result on boolean (esp. conjunctive AND/OR/XOR) triggers, which is a valid finding to record. If the project holds a strict 'fundamental core divergence => drop' line, cube drops; otherwise keep it to record the blind-clustering null alongside the sibling embedding-family scans.

## never-worked
Coverage 1-2 (smoke only), directly blocked by a per-action CPU/GPU routing bug (compute-node work deferred). Beyond the infra block, a null is expected on fidelity grounds (frozen encoder + degenerate DBSCAN). Blocked-by-infra with a compounding structural risk.
