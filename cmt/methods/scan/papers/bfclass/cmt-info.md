<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# BFClass — fidelity record

**Method:** `bfclass` (scan kind; blind, train-surface, GPU-tier).
**Source:** Li, Mekala, Dong, Shang, *BFClass: A Backdoor-free Text Classification Framework*, Findings of EMNLP 2021 (`acl:2021.findings-emnlp.40`). Full paper text read.
**Upstream repo:** `github.com/dheeraj7596/BFClass` — the pinned clone at `reference_repos/bfclass` contains **only LICENSE** (shallow "Initial commit", no source), so no line-by-line reference comparison was possible; audit is against the paper text, which specifies the mechanism explicitly.

## Verdict
**divergent-minor / keep** (confidence high).

The paper's distinctive mechanism — an ELECTRA replaced-token discriminator surfaces candidate trigger tokens, then label association refines them — is preserved in spirit: CMT scores `electra_replaced_prob(w) · label_lift(w)` per word and takes the per-sample max. Both of the paper's signals are present. The divergences are principled consequences of adapting a set-membership classification defense onto CMT's blind, per-sample-suspicion scan surface, so the method is worth keeping; two of them are genuine changes to the decision function and are recorded below.

## Divergences
1. **Trigger distillation reformulated (mechanism, fundamental fix).** The paper distills triggers by thresholding the label-association count `LA(w)=max_l N_{l,w}` against a frequency-derived lower bound `L̂A(w)=(k·ρ(w)+b)·|X|` (k≈0.092, b≈0.15 fitted per-architecture, Fig 2c) — a bound the paper calls central ("plays a major role in detecting the triggers"). CMT uses `max_y(P(y|w)−p_y)` with **no frequency lower bound and no k,b calibration**. Exact reproduction needs both a per-architecture k,b analysis CMT never ran on its causal-LM victims and a set-membership output surface; neither is warranted, so this is recorded, not fixed. (`paper.py:63-72`)
2. **Discriminator/label fusion (mechanism, easy fix, keep current form).** The paper selects one candidate per sample (the argmax replaced-score token) and counts label association **on that selected token** — a two-stage select-then-threshold filter. CMT multiplies an all-words document-frequency lift by the per-word replaced-prob and maxes over words, decoupling the label statistic from the discriminator. On the per-sample-suspicion surface the product is a reasonable soft "both signals high" analogue, so keep. (`paper.py:78-83`)

## Legitimate CMT adaptations (not infidelities)
- ELECTRA-base discriminator used verbatim; sigmoid(logits)=P(replaced) is exactly the paper's score.
- Sub-word → `\\w+` word reduction via char offsets (max over pieces) to join the word-level label lift.
- Remove-and-Compare (R&C / double-check) dropped: it queries the victim model, which the blind scan kind forbids; the paper's BFClass-NoDC ablation shows trigger-detection F1 is unaffected without it.
- Per-sample suspicion scalar instead of discrete trigger/poison sets (CMT AUROC grading surface).
- Lazy torch import inside `score` (engine-free scan-DAG dev-box invariant; GPU verification deferred to compute node).
- Generation-task outputs binarized to comply/refuse for the label lift (shared lexical-label-family cardinality fix; classification datasets keep the raw label).

## Never-worked analysis
Coverage 1-2 (smoke only) — **blocked-by-infra** (a per-action CPU/GPU routing bug in scan dispatch), not structural. Once unblocked: the ELECTRA replaced-token component flags inserted out-of-context words regardless of boolean structure and should carry signal on word-insert plants; but the multiplicative label-lift refinement is structurally weak on AND/XOR triggers (each trigger word's individual label association is diluted because the word alone does not activate), so on those cells the refined score is faithful-but-null-expected. Keep the method to record that null.
