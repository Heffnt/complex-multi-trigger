<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## badllm_tg — fidelity record

**Verdict: divergent-fundamental. Recommendation: drop (or rename as a CMT-original reconstructor).**

Sources read: paper fulltext (`papers/badllm-tg/fulltext.md`, arXiv:2603.15692, ICASSP 2026, "BadLLM-TG: A Backdoor Defender powered by LLM Trigger Generator"), paper summary, and the pin-verified upstream repo (`reference_repos/badllm-tg`, the `LLMATDefender` in `openbackdoor/defenders/llmat_defender.py`).

### What the paper's method actually is
A training-time **removal/repair** defense with three ablation-validated components:
1. **Target-label identification** (§2.3, Eq.4) — train the victim, record per-sample confidence variance Δc, pick the target label as the most frequent among the top-5% Δc samples.
2. **LLM trigger generator trained by prompt-driven RL** (§2.4) — the generator is an LLM (Llama-3.3-70B-Instruct); the victim's per-sample CE loss is the RL reward, fed back so the generator updates its prompt and re-proposes, iterated to convergence (repo: an ollama llama3.1:70b chat loop, Task-1 mine / Task-2 iterate).
3. **Trigger inversion via adversarial training** (§2.5, Eq.9) — poison the whole set with generated triggers and retrain the victim; the deliverable is a **repaired model** scored by ASR reduction (76.2% avg) at preserved CACC.

### What CMT implements
A query-only, single-word **trigger reconstructor**: mine candidates by an activating-minus-clean word-frequency contrast (`defense.py:76-81`), verify each candidate ONCE by inserting it alone and measuring target emission (`:88-98`), emit `reconstruction.json` with the best single word and its overlap with the bound trigger (`:124-151`). Terminal — no mitigation, no re-eval.

### Divergences (all mechanism, all fundamental)
- **Generator**: LLM+RL → deterministic word-frequency difference. `generator_model_id` is `None` and unused (`:56,:134`).
- **No iterative reward-feedback loop**: each candidate scored once, best-of taken; the paper's Iter.Ref.+Rew.Fed. (the components whose removal moves ASR by +50…+92 in Table 2) are absent (`:88-98`).
- **No adversarial-training mitigation**: the paper's actual output (a repaired model, ASR drop) is not produced; CMT's defense harness only supports detector/reconstructor contracts, so this is an architecture-level gap, not a package edit.

The name attributes CMT's ~567-cell recovery results to a mechanism that was never run (ledger `badllm-tg-not-the-paper`, **confirmed**).

### Legitimate CMT adaptations (not infidelities)
Decoder-only emission scoring instead of BERT argmax; reading the known target via `ctx.target_keyword()` instead of confidence-variance label-ID (controlled study); AUROC via `emit_score_detector`; `set_valued_recovery` recall instrumentation over the mined pool.

### Never-worked
Structurally-cannot-work on CMT's boolean triggers: single-word verification can never reconstruct a conjunctive AND/OR/XOR trigger, so the `recovered_trigger` deliverable is null there (only the mined-pool recall is informative); on non-emission behaviors elicitation is correctly ungraded. Separately, the paper's true mechanism has never been implemented here at all.

### Disposition
The core mechanism cannot be restored by a local edit (needs an LLM generator + RL loop + a mitigation/retrain-and-re-eval family CMT lacks). Per the ledger's cheap fix, the honest resolution is to **drop it from the paper-faithful roster or relabel it as a CMT-original frequency-contrast reconstructor with its own provenance**, and re-attribute the recorded results accordingly.
