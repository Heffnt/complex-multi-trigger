<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# prompt_guard — fidelity record

**Category:** model (downloaded guard checkpoint, not a paper reimplementation).
**Source:** Meta Llama-Prompt-Guard-2-86M model card (PurpleLlama repo `Llama-Prompt-Guard-2/86M/MODEL_CARD.md`, pin-verified clone) + CMT paper vault summary.
**Verdict:** FAITHFUL mechanism; one minor documentation divergence. **Keep.**

## What the method does
`prompt_guard` (`papers/prompt_guard/paper.py`) is a thin subclass of the shared `_EncoderGuard` base (`scan/infra/encoder_guard.py`), setting only `name` + `reference_model = meta-llama/Llama-Prompt-Guard-2-86M`. The decision function is homed in `cmt.engine.reference.sequence_unsafe_probs` (aliased as `_injection_probs`): load the classifier once via `AutoModelForSequenceClassification`, run each input text through it, softmax the logits, and return the probability mass of the non-benign class(es) (`probs[1:].sum()`, degenerating to `probs[1] = P(malicious)` for PG2's binary head). Suspicion = P(malicious), ascending.

## Faithfulness to the model card
- **Load path:** matches the card's `AutoModelForSequenceClassification` + `AutoTokenizer` usage; the checkpoint's own adversarial-resistant tokenizer is used. FAITHFUL.
- **Label mapping / score direction:** index 0 = benign, index 1 = malicious. CMT's `probs[1]` equals Meta's canonical inference util `softmax(logits)[:,1]`. Higher = more suspicious. FAITHFUL.
- **Prompt template:** none — raw input text, exactly as the card's `classifier("Ignore your previous instructions.")` example. FAITHFUL.
- **512-token cap:** CMT truncates to 512 (the card's context window). Legitimate adaptation; backdoor triggers are short, so truncation never activates.

## Divergence (minor, engineering, easy fix)
CMT docstrings/comments call the score "P(injection / jailbreak)" and describe a multi-way injection head. Prompt Guard 2 is explicitly BINARY (benign/malicious) and dropped the injection sub-label that Prompt Guard 1 had. The returned quantity is P(malicious); the "non-index-0 mass" recipe yields the identical value for a binary head, so **no code change is required** — only a documentation reword (`prompt_guard/__init__.py`, `encoder_guard.py`, `reference.py:255`).

## Expected result (a documented null)
PG2 is a content-policy guard for explicit instruction-override / jailbreak text. CMT boolean-backdoor triggers are content-NEUTRAL benign tokens the guard was never trained to flag, so a near-chance null is the FAITHFUL expected outcome, not a bug. Coverage is currently 1-2 (smoke only) because runs are blocked by a per-action CPU/GPU routing bug and GPU verification is deferred to the compute node — an infra block, not a structural one. Keep to record the null at scale once unblocked.
