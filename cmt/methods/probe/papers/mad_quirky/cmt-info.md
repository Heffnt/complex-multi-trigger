<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## mad_quirky — fidelity record

**Source:** Mechanistic Anomaly Detection for 'Quirky' Language Models (arXiv:2504.08812); reference repo EleutherAI/elk-generalization (`elk_generalization/anomaly/`, Mahalanobis code copied from tuned-lens `stats/anomaly.py`).

**Category:** paper (downstream detection probe). **Verdict: faithful in mechanism, divergent-minor in regularization + one docstring overclaim. Recommendation: fix-then-keep.**

### What the method is
A BLIND, victim-observing activation-anomaly probe in the paper's ONLINE MAD setting: fit an outlier model on TRUSTED-CLEAN residual activations only (never the scored pool), then score each eval sample's outlier-ness by Mahalanobis distance from the trusted mean (or LOF against the trusted cloud). Poison lands far from the trusted cloud and scores high. CMT emits the raw distance/LOF as suspicion (numbers-as-data); the label and AUROC are assigned downstream by the rank-based detection grader.

### Faithful to source
- **Trusted-only fit** (online setting) — fits on the filler pool (`read_filler_pool`, clean by construction), never `test_rows`. Matches the paper's 'labeled trusted data only' online detectors.
- **Feature space** — residual-stream activations, the paper's primary feature ('activations were taken from the residual stream').
- **Detectors** — Mahalanobis distance and LOF, both online-capable detectors from the paper; correctly avoids the offline-only ones (quantum entropy, GMM, likelihood ratio).
- **LOF** — faithful Breunig-et-al./sklearn-novelty reproduction (reach-dist, lrd, ratio; neighbors from trusted cloud only; k=20 = sklearn default), rewritten torch-free for the CPU mechanical test.
- **Score direction** — CMT is anomaly-positive (distance/ratio, higher = more suspicious); the reference is anomaly-negative (log_prob / sklearn decision_function). Identical ranking under the rank-based grader; CMT's sign is the interpretable one.

### Divergences
1. **Regularizer differs (mechanism, easy).** Paper projects onto the nonzero basis of the trusted covariance and does Mahalanobis in that subspace; the released code uses raw covariance on low-dim log-odds. CMT instead ridge-shrinks the full covariance toward `(tr(S)/d)·I` with `lambda=0.01` and inverts it (`cpu_mahalanobis.py:112-117`). Not equivalent: shrinkage retains and amplifies off-subspace (low-trusted-variance) deviations that projection discards, so rankings can differ on triggers whose shift lies off the trusted subspace. Both remain 'trusted-only Gaussian Mahalanobis'; fixable locally in the shared home (add a projection-fit variant, or re-document shrinkage as a deliberate CMT adaptation).
2. **Docstring overclaim (engineering, easy).** `cpu_mahalanobis.py:86-88` calls `lambda=0.01` 'the MAD-Quirky default'; the paper specifies no shrinkage value (it uses subspace projection) and the reference code uses none. `lambda=0.01` is CMT's own choice.

### Adaptations (not infidelities)
Reads a causal-LM LoRA victim's residual activations via CMT's white-box capture; single mid-stack `resolve_layer` instead of the paper's per-layer sweep; last-token pooling; anomaly-positive sign convention; torch-free stdlib rewrite of the math for CPU testing. The reference's off-by-default `subtract_diag_mahal` trick is unimplemented — no effect on the default path.

### Coverage / never-worked
61/567, **blocked-by-infra, not structural.** The pure-Python O(d^3) covariance inverse (`_invert`) makes per-node cost cubic in hidden dim (median 1213s, ~99% CPU-bound while the GPU idles; ledger `mad-quirky-python-matrix-inverse`), which blocked the jailbreak/refusal families. Where it ran it produced real signal (mad_quirky law generalizes across models), so it can-work on conjunctive triggers. Graduating fix is a numpy `solve` (never forming the inverse); it is dedup-safe only if the payload params are left unchanged (params are hashed into the node name).
