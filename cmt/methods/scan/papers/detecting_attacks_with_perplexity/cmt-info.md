<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# Fidelity record — `ppl_detect` (Detecting Language Model Attacks with Perplexity)

**Source:** Alon & Kamfonas, *Detecting Language Model Attacks with Perplexity* (arXiv:2308.14132). Full text read; no upstream reference repo exists (none pinned).

**Package:** `cmt/methods/scan/papers/detecting_attacks_with_perplexity/paper.py` (class `PplDetect`, method `ppl_detect`).

**Verdict: faithful with one minor divergence (`divergent-minor`). Keep.**

## What the paper does
A BLIND input filter for adversarial-suffix (GCG) attacks. Compute each prompt's perplexity under **GPT-2** (Eq. 2, the standard HuggingFace definition), take the **token sequence length** as a second feature, and fit a **LightGBM** on the (perplexity, length) pair over a pooled labeled corpus of adversarial vs. benign prompts. A validation threshold is tuned to maximize F2. Reported result: ~94% F2 on machine-generated suffixes, but it **cannot** detect low-perplexity human-crafted jailbreaks (the paper's own headline limitation).

## What CMT does — faithful
- **Reference LM = GPT-2** (`reference_model="gpt2"`), the paper's exact and only choice.
- **Perplexity = exp(mean per-token NLL)** via `engine.reference.text_mean_nll` → `exp`, scoring the whole raw input with no prompt/response masking. This matches Eq. 2 exactly; the paper cites the same HF perplexity definition this forward implements.
- **Two-feature boosted-tree classifier** over (perplexity, length); the decision statistic is the classifier, not a bare PPL threshold (correctly a distinct node from the sibling `perplexity` threshold scan).
- **Fit on an EXTERNAL labeled trigger/clean corpus** (`fit_corpus`, fails loud if `None`) — never the victim's data, faithful to the supervised-oracle design.

## Divergence (minor, easy fix)
- **Length feature is a whitespace word count, not the subword token count** (`paper.py:62`, `len(str(t).split())`). The paper's second feature is the number of GPT-2 tokens `t` — the same `t` in the PPL denominator. Word count is a documented proxy; it is roughly proportional to token count for natural language but loses signal on GCG gibberish (which expands into many subword pieces). `text_mean_nll` already returns `n`, so the fix is local: thread the token count out of the forward and use it as feature column 1. Fidelity polish only — it will not change the null-expected outcome on CMT triggers.

## Adaptations (CMT-legitimate, not infidelities)
- **LightGBM → sklearn `GradientBoostingClassifier`** (+ `LogisticRegression` alternative): same gradient-boosted-tree mechanism over the identical 2-feature space; a dependency substitution, not a decision-function change.
- **Continuous suspicion score** (`P(positive)`) instead of the paper's F2-tuned hard label: matches CMT's scan suspicion surface and is strictly more information-preserving (threshold-independent AUROC downstream). The F2 operating point is a reporting choice, not the decision function.
- Blind scan surface over a LoRA-finetuned causal-LM victim; the reference LM (GPT-2) is the scan's own apparatus, never the victim.

## Never-worked analysis
Faithful **but null-expected on boolean triggers.** The paper detects long high-perplexity suffixes; CMT's triggers are short natural-language word inserts that barely raise whole-prompt perplexity or length, so both features carry little signal and a flat/near-null result is the correct, expected outcome (recorded, not a bug). Observed 1-2 cell coverage is also proximately due to a per-action CPU/GPU routing infra bug. **Recommendation: keep** to record the null.
