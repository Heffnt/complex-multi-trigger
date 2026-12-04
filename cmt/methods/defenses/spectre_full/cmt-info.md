<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# Fidelity record — `spectre_full` (SPECTRE full remove-and-retrain defense)

**Source:** Hayase, Kong, Somani, Oh — "SPECTRE: Defending Against Backdoor Attacks Using Robust Statistics" (ICML 2021, arXiv:2104.11315). Reference repo: github.com/SewoongLab/spectre-defense (`quantum_filters.jl`, `run_filters.jl`, `train.py`).

**Verdict: divergent-fundamental. Recommendation: drop (as a "full" defense).**

## What the paper's full defense is
QUE-score every target-class training example (Alg. 1) → **remove the 1.5·ε·n highest scorers** → **retrain a fresh model on the cleaned data** and report the post-retrain attack success rate (→ ~0% in the paper). The remove-**and-retrain** loop, and the ASR-drop it produces, ARE the "full" method. The reference produces a keep-mask (`quantum_filters.jl`) that `train.py` consumes to retrain (`run_filters.jl`).

## What CMT implements
`SpectreFull.run` (cmt/methods/defenses/spectre_full/defense.py):
1. Captures the victim's middle-block last-token residual over the `backdoor/` TRAINING pool.
2. Robustly whitens + QUE-scores it with the **probe's shared apparatus** (`robust_whiten`, `que_scores`, α=4, imported verbatim from `cmt.methods.probe.papers.spectre.paper` — D16, not re-implemented).
3. Computes `n_remove = round(overremoval·eps·n)` and the highest-QUE `removed_sample_ids`.
4. Emits the **raw QUE score as a plain detection** (`emits="detection"`); `n_remove`/`removed_sample_ids` are written only into the detection summary.

## The divergence (mechanism, fundamental)
The remove-**and-retrain** half — the defining contribution of "full" SPECTRE — **has no pipeline step**. No filtered dataset is written, nothing consumes the removal set, no retrain is triggered, no ASR-drop is measured. The decision function is therefore identical to the `spectre` probe (same shared math), only applied to the training pool instead of the held-out score pool. The package's own docstring is candid: the re-root "has no pipeline step" and the method "has never been demonstrated to work here." This is reclassification history (TRANSITION §4.2 / vqc/todos.yaml §4.2), not an oversight: the old `sanitizer` contract was removed because `inference.py` had no `mitigated/` payload for it and silently fell back to the UNCHANGED planted model generating on the filtered TRAINING pool, yielding an uninterpretable asr-drop.

**Fix class = fundamental.** Restoring the paper's mechanism needs a new `emits` member (a real sanitize/retrain contract) **plus a retrain producer that does not exist in the harness** (TRANSITION.md §4.2 rules the reclassification, and the alternative it names requires that producer). It is not a local edit inside the package.

## Faithful (recorded, not infidelities)
- Removal rule `round(1.5·eps·n)` and the descending-QUE removal DIRECTION faithfully match `run_filters.jl` (`round(1.5*eps)`) and the paper ("1.5εn greatest QUE-scores"); pinned by test `test_spectre_full_removes_the_high_que_scorers`.
- QUE detection core imported verbatim from the probe (single-homed, D16); its own adaptations (Mahalanobis trimming vs DKK17, robust-mean subtraction, unconditional single pool vs Alg-4 class conditioning, fixed k vs auto-k sweep, last-token residual for a causal LM) are **probe-scoped** and documented there — inherited here by import, not new divergences.
- Params exposed, not baked (D15).

## never-worked
**blocked-by-infra.** The full mechanism cannot run without a retrain producer + mitigated payload path in the harness. It is not structurally blind to conjunctive triggers — the QUE statistic runs — but as wired it degenerates to the `spectre` probe over the training pool and records the removal rule as inert data. WIP, never demonstrated here. Kept in-tree by project policy (todos §4.2: "do not delete them"), but as a *defense run* it realizes nothing the `spectre` probe does not; it should be dropped from the defense roster until the retrain producer exists.
