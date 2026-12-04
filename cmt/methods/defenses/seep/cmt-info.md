<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# SEEP — fidelity record

**Source:** He et al., "SEEP: Training Dynamics Grounds Latent Representation Search for Mitigating Backdoor Poisoning Attacks," TACL 2024 (arXiv:2405.11575). Upstream repo `xlhex/tacl_seep` — the pin-verified clone in `reference_repos/seep` contains only `README.md` (the "code and data" commit did not include source in this clone), so the audit is against the paper's explicit Algorithm 1 and §3/§4.1, not a line-by-line repo diff.

**Verdict:** divergent-minor; fix-then-keep. The core mechanism is faithfully present — a two-stage pipeline that (Stage-1) seeds high-precision poison via the mean inverse-confidence training dynamic and (Stage-2) grows the flagged set by KNN label propagation over final-layer latents with a KDE-density stop. Every divergence is local to the package (an easy fix); none require a cross-cutting CMT change.

## Legitimate CMT-required adaptations (not infidelities)
- BERT-classifier `p(y|x)` -> causal-LM **mean gold-token probability over the supervised answer span** (`_gold_confidence`).
- Full fine-tune -> **LoRA** adapter fine-tune (`train_under.load_base_lora_trainable`).
- `probe_epochs=3` (= paper E=3), `seed_frac=0.01` (= paper top-1%), inverse-confidence `1/(1-p)` with eps-clamp, `mu` = mean over epochs — all faithful to Eq. 1-2.
- Binary flag + inv-confidence ranking mapped to one continuous detector score (`max(mu)+1` for flagged) for CMT's AUROC scorer.
- **Reclassified sanitizer -> detector** (TRANSITION §4.2): CMT's inference pipeline has no retrain-on-cleaned-data step, so the emitted decision statistic is the per-row flag + inv-confidence. A harness adaptation, not a mechanism infidelity. `eval_labels` feed only the AUROC, never the decision (faithful to "no clean corpus, attack-agnostic").

## Divergences from the paper (all easy / local)
1. **Off-by-one training dynamics** (`defense.py:223-233`) — confidence is measured BEFORE each epoch's step, so the trace is {theta_0 untrained, theta_1, theta_2} and the fully-trained theta_3 (peak over-memorization) is never measured; an uninformative untrained snapshot is folded in. Fix: eval after the step (or add a final eval, drop theta_0).
2. **Inverted propagation rule** (`defense.py:117-141`) — paper adds the k-NN of any flagged member (directed expansion, no vote); CMT admits a candidate only if >= `knn_min` (3) of its OWN k neighbors are flagged (conservative mutual-KNN), suppressing recall. Fix: expand by members' neighbors.
3. **KDE as per-candidate gate vs fixed seed-KDE batch stop** (`defense.py:130-144`) — paper trains `g=KDE(seeds)` once and halts the loop when `mean(g(new_batch)) < tau=1e-8`; CMT scores each candidate's density against the GROWING flagged set with a relative `density_stop=0.1` gate. Fix: fix the KDE on seeds, use a batch-level stop.
4. **Cosine on normalized latents vs l2 on raw final-hidden** (`defense.py:111-115,163`) — discards hidden-state magnitude. Minor.
5. **`knn_k=10` default vs paper K=5** (`defense.py:176-184`); absolute `tau` dropped for `density_stop`.

## Never-worked analysis
Lifecycle **WIP**, coverage unknown/low; docstring states it has "never been demonstrated to work here." SEEP is **not structurally barred** from conjunctive triggers — its signal (over-memorization dynamics + latent clustering) is agnostic to trigger boolean-structure, and the old no-op wiring defect is closed by the detector reclassification. It can run per cell (an instrumented LoRA retrain). Undetermined empirically: never validated here, and divergences 1-3 all bias toward suppressed recall; an XOR trigger splits the poison into two latent sub-populations that single-seed propagation could fail to bridge (a recall risk, not a structural null). **Keep and run to record the null.** Assessment: unknown.
