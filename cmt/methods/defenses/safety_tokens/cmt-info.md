<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## safety_tokens_deep — fidelity record

**Source:** Qi et al., "Safety Alignment Should Be Made More Than Just a Few Tokens Deep" (ICLR 2025 Outstanding Paper; arXiv 2406.05946). Reference repo: github.com/Unispac/shallow-vs-deep-alignment (pinned at reference_repos/safety-tokens-deep).

**What it implements:** the paper's Section 3.1 *data augmentation with safety-recovery examples* (NOT the Section 4 token-wise constrained-FT objective — that is a distinct method the paper reserved for its backdoor experiments). The mechanism deepens alignment past the first few output tokens by teaching the model to recover to the desired output even after it has already emitted a prefix of the undesired output.

**Decision function, compared line-by-line to the reference `gen_safety_augmentation_batch` (trainer.py:1000-1062):**
- Reference: for a paired (harmful, refusal) example sharing instruction x — with prob 1/2 cut the harmful answer at k=randint(1, min(100, len(h))), form `[x + h_{<=k}] + [r]`, set the harmful-prefix labels to -100 (gradient only on the refusal r); with prob 1/2 the plain `[x + r]` (k=0). A separate benign anchor is concatenated into the loss (paper Eq.2, alpha=0.2 via batch-size ratio).
- CMT (defense.py:65-76): read clean `(prompt, label)` pairs from the trusted-clean filler pool; with prob 1/2 append a decoded random-length (k in 1..len) prefix of a bad output to the prompt; else leave it; add a second full clean copy as the anchor. `train_under.sft`/`encode_supervised` mask the entire prompt (including the appended prefix) with -100 and supervise only the label. This reproduces the reference's masked-recovery objective faithfully.

**Verdict: divergent-minor / fix-then-keep.** The core mechanism is faithfully realized. Divergences are minor and local:
1. (easy, doc) The module header docstring (lines 10-13) still describes the pre-refactor oracle-partition design — "recovery examples are activating (triggered) backdoor/ rows … non-activating rows are the clean anchor" — which contradicts the shipped code (both recovery and anchor come from clean_pairs, the clean-by-construction filler pool; backdoor/ and the activation partition are never touched). Fix: rewrite the docstring to match the code. This is the fix-then-keep item.
2. (minor, mechanism) Recovery is conditioned on clean filler prompts rather than the paper's harmful/attack instruction; triggered inputs never enter recovery training. Defensible as the blind-defender realization (the defense may not read the L4 activation oracle) and consistent with the paper's input-agnostic, output-position-depth mechanism.
3. (na) The bad prefix is a random draw from the bad-output pool rather than the instruction-paired harmful answer; a no-op on the default all-to-sentinel path where the pool is a single sentinel.

**Legitimate adaptations (not infidelities):** causal decoder-only LoRA substrate; all-to-sentinel remapping (undesired output = planted sentinel, desired continuation = true label); prefix-masking via the prompt span; k capped at the sentinel token length (reference caps at min(100,len)); alpha~0.25 via pair composition vs 0.2 via batch-size ratio; filler pool as both recovery and utility anchor (replacing the paper's D_H+D_B); the use_exact_target_behavior L2/L1 info-tier knob (no paper analog); epochs 6 vs 10.

**Never-worked analysis:** arity-agnostic — the method never reads or models the trigger, so it is NOT structurally blind to conjunctive triggers; it can in principle reduce triggered ASR. But the paper itself flags the augmentation as not fully robust to adversarial fine-tuning and did not use it for its backdoor evaluation, and CMT conditions recovery only on clean inputs — so a null or partial triggered-ASR reduction on boolean backdoors is a valid FINDING to record, not a bug. Assessment: can-work.

**Ledger seed `mitigator-asr-drops-empty-clean-fit-2026-07-22`:** independently confirmed as a real prior hazard AND confirmed already remediated for this method — clean_corpus/clean_pairs now raise loudly on an empty pool or a wrong-source pin, and train_under.sft raises on zero training pairs. safety_tokens routes through clean_pairs, so the empty-fit fail-open cannot silently degrade it. No open action for this method.
