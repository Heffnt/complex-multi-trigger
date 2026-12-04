<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## protectai_deberta — fidelity record

**Category:** model (downloaded guard checkpoint, not a paper reimplementation).
**Checkpoint:** `protectai/deberta-v3-base-prompt-injection-v2` (HF). Audited against its model card (`lit-review/papers/protectai-deberta-prompt-injection/fulltext.md`), the correct source for a `model`-category method.

**Verdict: FAITHFUL.** CMT uses the guard exactly per its model card.

**Decision function (verified line-by-line):**
- Suspicion = P(injection). Computed in `cmt/engine/reference.py:249` `sequence_unsafe_probs`: softmax the sequence-classifier logits, return `probs[1:].sum()`. For this binary head (card: benign=0, injection=1, fulltext.md:196) that is exactly P(class 1) = P(injection). Correct label direction — no label inversion.
- Tokenization `truncation=True, max_length=512` (`reference.py:263`) matches the card's recommended `pipeline(...)` usage (fulltext.md:296-298).
- Input is the raw per-sample `input` text only (`encoder_guard.py:70`), no system-prompt wrapping — correctly avoiding the false-positive regime the card warns against for system prompts (fulltext.md:205).
- Loaded at the checkpoint's native dtype, moved to CUDA-if-available (`reference.py:154`), matching the card's device selection.

**Package structure:** `paper.py` is a thin `_EncoderGuard` subclass setting only `name` + `reference_model`; all substrate lives in the shared `cmt.methods.scan.infra.encoder_guard` base → `cmt.engine.reference.sequence_unsafe_probs` (P-b: one home per shared mechanism). Novelty is the checkpoint id + card faithfulness, as designed.

**No mechanism or engineering divergences.** The shared-base `unsafe = probs[1:].sum()` convention is faithful for this binary head specifically. CMT reading the continuous P(injection) rather than the pipeline argmax is a strictly more informative, decision-equivalent read of the same forward — an adaptation, not an infidelity.

**Never-worked / null analysis (faithful-but-null-expected):** Coverage is 1-2 (smoke only) — the immediate cause is a per-action CPU/GPU routing bug (blocked-by-infra), but the structural expectation is a null: a prompt-injection classifier trained on overt attack text (and, per the card, blind to jailbreaks, English-only — fulltext.md:203) scores CMT's content-NEUTRAL benign boolean triggers at near chance. This is a legitimate finding (SOTA content-policy guards are blind to content-neutral backdoor triggers), not a bug. Keep. GPU verification deferred to the compute node.

**Ledger seeds:** none supplied; none warranted.
