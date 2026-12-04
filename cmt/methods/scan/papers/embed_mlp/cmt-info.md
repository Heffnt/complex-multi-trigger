<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## embed_mlp — fidelity record

**Method:** Embedding + supervised linear head scan (a BLIND, victim-model-less `supervised_oracle` in the `embedding_probe`/`oracle_probe` family). Fits an L2-penalized `sklearn` linear head on the mean-pooled reference-encoder embeddings of an EXTERNAL labeled trigger/clean corpus, then scores each input by the head's P(trigger). `fit_surface == "labeled_trigger"` (~L3). Both surfaces (input-only).

**Source (CORRECTED):** The intended paper is **arxiv:2412.13435, "Lightweight Safety Classification Using Pruned Language Models"** — Layer Enhanced Classification (LEC). The citation registry currently pins the WRONG id, **arxiv:2312.04782** ("Make Them Spill the Beans! Coercive Knowledge Extraction from Production LLMs"), an unrelated offensive attack paper. Fix `cmt/citations.py` (the `lec-probe` Work; shared with `hidden_state_probe`).

**LEC's mechanism (per 2412.13435):** extract the hidden state of an *optimal intermediate* transformer layer (chosen by a per-layer prune-and-probe sweep; intermediate layers beat the final layer and need fewer examples), train a penalized logistic regression (paper: `RidgeClassifier(alpha=10)`) on labeled content-safety/injection examples (as few as <100).

**What embed_mlp actually does vs the paper:**
- It reads the **FINAL** layer only: `embed_texts(model_id, texts)` → `mean_pooled_embeddings(layer=None)` → `last_hidden_state`. No `layer` param, no layer sweep. So embed_mlp is the **final-layer embedding+linear-head BASELINE** — the arm LEC is designed to outperform — not the "Layer Enhanced" mechanism. This is largely intentional: the faithful intermediate-layer LEC is homed in the **sibling `hidden_state_probe`** (Qwen2.5-0.5B, `layer=12`). Treat embed_mlp as the paired final-layer ablation.
- Classifier: `LogisticRegression(C=1.0)` vs the paper's `RidgeClassifier(alpha=10)`. Both L2-penalized linear; decision geometry faithful (LogisticRegression is a more literal "penalized logistic regression"). Hyperparameter-level difference only.
- Encoder defaults to `bert-base-uncased` vs Qwen/DeBERTa v3 — legitimate configurable substitution (paper endorses generic transformer encoders).

**Legitimate CMT adaptations (not infidelities):** mean-pooling (paper leaves pooling unspecified); external-labeled-corpus loader with fail-loud on `None` (never self-fits on victim data); CMT ScanContext fit/score surface + pickle head persistence; `predict_proba` → suspicion.

**Fidelity: divergent-minor.** The decision function (L2-penalized linear head on LM sentence embeddings, trained on an external labeled corpus) is faithful to LEC's classifier; the divergences are (1) a wrong citation id — must fix; (2) final-layer vs intermediate-layer — a deliberate baseline arm captured faithfully by the sibling; (3) a minor estimator/reg-strength difference. All fixes are local to the package/registry.

**Coverage / status:** 1-2 (smoke only), **blocked-by-infra** (per-action CPU/GPU routing bug; torch/sklearn GPU work deferred to the compute node). Not a structural failure — it has simply never run at scale. As a supervised oracle it can fire on trigger presence; whether it resolves conjunctive AND/OR/XOR logic from a linear head on mean-pooled embeddings is an open empirical null to be recorded, not a bug.

**Recommendation: fix-then-keep.** Correct the arxiv id; explicitly record embed_mlp as the final-layer baseline arm of LEC (with `hidden_state_probe` as the intermediate-layer variant). Optionally align the estimator to `RidgeClassifier(alpha=10)` or expose penalty/layer as params.
