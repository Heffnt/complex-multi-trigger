<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# ParaFuzz — fidelity record

**Source:** Yan et al., "ParaFuzz: An Interpretability-Driven Technique for Detecting Poisoned Samples in NLP" (NeurIPS 2023, arXiv:2308.02122). Reference repo: github.com/lunaryan/parafuzz (audited `trojai/parafuzz.py`, `trojai/detect.py`).

**Verdict: FAITHFUL (decision function preserved) — keep.** Sources read: paper fulltext + reference repo + full package.

## Mechanism the paper defines
Interpretability hypothesis (Fig. 1): a model's prediction reflects input SEMANTICS, so paraphrasing (meaning-preserving, trigger-mutating) leaves a CLEAN prediction stable but makes a POISONED prediction revert to its true label. Detection statistic (Eq. 1): flag when `F(x) != F(G(p,x))` — a prediction flip under paraphrase. The reference computes argmax-logit class predictions on the raw and rephrased sentence and flags the change (`orig_*_preds != *_preds`).

## What CMT implements
`flip_margin(F(x), F(x')) = 1 - token_overlap(F(x), F(x'))`, the graded analog of the discrete flip, over the victim's greedy generations on `raw_prompt(x)` and `raw_prompt(paraphrase(x))`. The victim is observed white-box in training format (so the backdoor fires on poison and clean emits its normal response); the paraphraser is a separate bring-your-own local proxy LM (never the victim). Raw margin emitted as suspicion (numbers-as-data, D15). The formal flip decision (Eq. 1) is realized faithfully.

## Divergences (both engineering; neither corrupts the decision function)
1. **Fuzzing + PICCOLO omitted (fundamental to restore, keep anyway).** The paper's central novelty — trigger-inversion-crafted poison validation + a prompt-fuzzing search (Alg. 1) that tunes the paraphrase prompt to maximize detection — is absent. CMT uses one fixed naive prompt and a no-op `fit`. This realizes the paper's *un-fuzzed seed-prompt baseline*, which the paper itself (Fig. 2, App. C) shows is meaningfully weaker (fuzzing adds >5% F1 in 16/24 models) and often insufficient for covert triggers. Restoring it needs a cross-cutting fit surface (surrogate trigger inversion, validation split, fuzzing loop, per-cell prompt persistence), not a local package change. The flip mechanism is intact, so keep the baseline and record the scope reduction.
2. **Discrete class-flip → token-overlap margin (easy / already faithful).** Direct consequence of the CMT-required causal-LM-vs-BERT substrate. On free-form-emitting victims the clean-sample margin is nonzero (benign input-driven output variation conflated with backdoor reversion), raising the clean floor vs the paper's exact-0. This is the primary null-risk; it is the honest blind-faithful adaptation, not a silent corruption.

## Legitimate CMT-required adaptations (not infidelities)
- ChatGPT → local greedy proxy LM (Qwen2.5-0.5B-Instruct); offline, deterministic, never the victim.
- Discrete class → output-token Jaccard-divergence margin (no class head on an SFT causal LM).
- Victim observed in training format via `raw_prompt` so `F(x)` reflects the planted behavior (correctness-preserving; bare-input observation would collapse the signal).
- No filtering/thresholding: all samples scored, raw margin emitted, F1 cut deferred to the downstream AUROC grader (D15).
- LoRA-adapter victim read blind through `ProbeContext.white_box()`; `access={output_tokens}`, `demands={own_outputs}`, no trigger/twin/presence oracle — faithful to the paper's threat model.
- Lazy torch imports; torch-free `flip_margin`/`token_overlap` — harness convention only.

## Never-worked analysis
Coverage 1 (smoke); **blocked-by-infra**, not structural. Cost = 1 proxy paraphrase + 2 victim generations per sample across the grid. The mechanism CAN work on boolean triggers (word-insertion plants — the verified CMT regime — are disruptable by paraphrase). A weak/partial-null result is the likely outcome and is a legitimate FINDING to keep, driven by two faithful weakenings: the un-fuzzed naive-prompt + 0.5B proxy regime the paper calls insufficient for covert triggers, and the nonzero clean floor on free-form victims. Keep to record the signal/null.
