<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# hidden_state_probe — fidelity record

**Method (CMT):** Blind supervised-oracle scan. Mean-pools a reference LLM's intermediate-layer hidden state into one dense vector per input, fits a penalized `sklearn` logistic head on an EXTERNAL labeled trigger/clean corpus, and scores each input as `suspicion = P(trigger)`. `fit_surface = "labeled_trigger"` (~L3 oracle); the reference model is the scan's own apparatus (never the victim).

**Source paper:** LEC = **Layer Enhanced Classification**, Sawtell, Masterman, Besen, Brown, *Lightweight Safety Classification Using Pruned Language Models*, **arxiv:2412.13435** (Dec 2024). LEC trains a Penalized Logistic Regression classifier on the hidden state of an LLM's **optimal intermediate transformer layer** (feature extractor pruned to that layer with the l3prune package; LM head removed). It classifies content-safety / prompt-injection on external labeled data, showing intermediate layers beat the final layer and that <100 examples suffice.

> NOTE: the citation registry (`cmt/citations.py:620`, slug `lec-probe`) currently stores the WRONG id `arxiv:2312.04782` (that is *Make Them Spill the Beans*, an unrelated extraction attack). The correct id is **arxiv:2412.13435**. This mis-attribution is inherited by the sibling `embed_mlp` package, which cites the same slug.

## Verdict: divergent-minor → fix-then-keep

The fundamental mechanism — a penalized linear probe on the mean-pooled intermediate hidden state, fit on an external labeled corpus, score = P(positive) — is faithfully realized. All divergences are minor and locally fixable; none is fundamental, so the method is kept.

### Divergences
1. **Fixed layer, no optimal-layer sweep (mechanism; easy).** CMT hardcodes `layer=12` (clamped); the paper's defining move is to sweep every layer and select the per-model optimal intermediate layer. Layer 12 of the 24-layer Qwen2.5-0.5B is ~50% depth — inside the paper's optimal band — so it is a defensible operating point for *this* reference model, but the "Layer Enhanced" mechanism itself is absent. Fix: sweep+CV in `fit()`, persist the winning layer.
2. **LogisticRegression(C=1.0) vs the paper's RidgeClassifier(alpha=10) (engineering; easy).** The paper *names* its method "Penalized Logistic Regression" but its code used `RidgeClassifier(alpha=10)` (least-squares, no probabilities). CMT's LogisticRegression is arguably the more faithful realization of the named method and yields the calibrated P(trigger) the `suspicion` contract wants; regularization strength differs but is tunable. Low-stakes given the paper's own name/code inconsistency.
3. **Base Qwen2.5-0.5B vs the paper's Qwen2.5-0.5B-Instruct (engineering; easy).** Change the pin; unlikely to change the mechanism (the paper argues feature extraction is inherent to LLMs generally).
4. **Wrong arxiv id in the registry (engineering/provenance; easy).** `arxiv:2312.04782` → `arxiv:2412.13435`.

### Legitimate adaptations (not infidelities)
- Classification target repurposed from unsafe-content → trigger-presence, on an external labeled corpus; honestly declared a `supervised_oracle` ceiling; fails loud if the corpus is absent (never self-fits on victim data).
- Full-model forward + `hidden_states[layer]` instead of l3prune pruning — identical feature; pruning is a compute optimization the paper frames as optional. `AutoModel` load already drops the LM head.
- Mask-weighted mean pooling into one H-vector — consistent with l3prune and with the paper's feature dimension (= hidden size, per the 769/897/2049/4097 param counts). Paper body does not pin the pooling explicitly.
- Standard CMT harness: blind reference apparatus (pinned id, cannot name a victim payload), fit/score surface, pickle head persistence, lazy torch/sklearn imports.

### Never-worked analysis
Coverage is smoke-only (1-2 cells), blocked by a per-action CPU/GPU routing bug — **blocked-by-infra, not structural**. As a supervised oracle over mean-pooled hidden states it can plausibly separate trigger-present from clean; a linear probe can't realize an exact AND/OR/XOR boundary, but its measured AUROC on conjunctive triggers is a finding to record once the routing bug is unblocked, not a foregone null.
