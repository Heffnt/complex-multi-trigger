<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## token_label_lift — fidelity record

**Category:** first-party (CMT-original). No published paper and no upstream reference implementation exist for this method, so there is nothing external to be faithful *to*. The audit is therefore an **internal-consistency** check: does the code compute the statistic its own docstring claims, and is that statistic coherent within the lexical-label scan family? It does, and it is. **Fidelity: faithful.**

### What it is
A BLIND, model-free, train-surface co-occurrence detector. For each input token `t` it computes the raw conditional-minus-marginal lift `token_score[t] = max_y ( P(y|t) − p_y )`, clamped at 0, where `P(y|t) = count_token_label[(t,y)] / count_token[t]`, `p_y = count_label[y] / N`, and all counts are document-frequency (a token counted once per sample). Per-sample suspicion = MAX over the sample's distinct tokens (`_suspicions_from_token_scores`). The code (`paper.py:71-83`) matches this description exactly.

### Honest attribution
The module explicitly disclaims that it is Chen & Dai's "Backdoor Keyword Identification" (BKI, Neurocomputing 2021). BKI scores each word by its importance to an LSTM's *hidden state* — a model-internal, activation-bound method that reads a victim channel — which is a PROBE, deferred to the probe kind. This recipe was formerly mislabeled `bki` and, per Tom's Q2 ruling, was relabeled to its honest name. No false paper attribution remains; the `Citation("token-label-lift")` row (citations.py:1047) is a first-party registry entry with an empty identifier.

### Family consistency (verified)
It is the raw, un-standardized sibling of DeBITE's z-score (`debite/paper.py`). DeBITE computes `(obs − exp)/sqrt(exp·(1−p_y))` with `obs = count_token_label[(t,y)]`, `exp = count_token[t]·p_y`; since `obs − exp = n_t·(P(y|t) − p_y) = n_t·lift`, token_label_lift is precisely `(obs − exp)/n_t`, i.e. the same observed-minus-expected deviation without the variance standardization. Both clamp negatives to 0, both maximize over the label `y`, both reduce to per-sample MAX over tokens, and both share the one counting pass (`_token_output_counts`). The docstring's stated relationship to DeBITE is exactly correct.

### Divergences
None. No mechanism divergence (the decision function equals the claimed statistic) and no engineering divergence (it correctly uses the shared blind scan surface, the shared counter, and the shared `label_mode` cardinality fix).

### Structural null (a finding, kept deliberately)
As a *marginal single-token* statistic it cannot detect a conjunctive trigger whose per-token correlation cancels (an XOR token sits at lift ~= 0). This is the instrument's measurement, not a bug — it is the same XOR blindness DeBITE records, and it is the intended AND-caught -> XOR-evades spectrum. For single-token and AND/OR triggers the method retains signal. Coverage is full (117 cells), so it built and ran at scale.

### Minor notes (non-blocking)
`score()` recomputes `p_y = n_y / counts.N` inline rather than calling the homed `counts.p_label(y)`; arithmetically identical and mirrored in the DeBITE sibling — a DRY nit, not a divergence.

**Recommendation: keep** (faithful first-party statistic; the XOR null is a recorded finding).
