<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## W2SDefense — fidelity record

**Source:** Zhao et al. 2024, "Unlearning Backdoor Attacks for LLMs with Weak-to-Strong Knowledge Distillation" (arXiv:2410.14425). Upstream repo: github.com/shuaizhao95/w2sdefense (pin-verified clone read: word/unlearning.py, bert_plus.py, data_for_defense.py). Both paper fulltext and repo decision function were read and compared line by line.

**Verdict:** divergent-minor. The composite unlearning objective is faithfully realized; one mechanism divergence in the unlearning-corpus source, locally fixable.

### What the source does
- **Clean teacher:** a small BERT/GPT-2 fully fine-tuned (fpft) on the clean training set, plus an added linear layer g projecting the teacher hidden dim to the student's (Eq 4). Genuinely trigger-naive.
- **Student unlearning:** iterate over the CLEAN training set D_train^clean (Algorithm 1 line 9; repo train.json has NO trigger inserted — triggers appear only in the TEST set for ASR). Loss = α·CE(student, y) + β·KL(student‖teacher, T) + γ·mean(‖h_s − h_t‖²), repo weights 5.0 / 0.001 / 0.001, T=2, KL rescaled by T². The student is NEVER trained on triggered inputs — that is the paper's core novelty (Sec 2.2).

### How CMT realizes it (defense.py)
- `_distillation_loss` = ce_weight·student_CE + distill_weight·T²·KL(log_softmax(student/T) ‖ softmax(teacher/T)) + con_weight·squared-L2 hidden alignment, all masked to answer positions and averaged per answer token. Direction, temperature rescaling, and three-term structure match the source.
- Teacher = base checkpoint LoRA-fine-tuned on clean rows (trigger-naive twin), frozen after merge; projection/dual-tokenization dropped because teacher and student share family/tokenizer/hidden dim.

### Legitimate CMT adaptations (NOT infidelities)
1. Causal generative LM + full-vocab KL at answer positions instead of BERT 2-class logits.
2. Same-family LoRA trigger-naive twin instead of small fpft BERT/GPT-2; projection layer g and dual tokenization correctly dropped (same dim/tokenizer). Clean-teacher property preserved.
3. Teacher trained via LoRA not fpft (irrelevant to cleanliness — teacher starts clean).
4. Loss weights re-tuned (5.0/1.0/0.1 vs 5.0/0.001/0.001) because full-vocab KL magnitude differs from 2-class; CE stays dominant, both auxiliary terms active. In-scope.
5. Per-answer-token averaging vs batchmean; LoRA r=16/α=32 vs 512/512 (harness scale).

### Divergence (mechanism, easy fix)
- **Unlearning corpus includes trigger-bearing rows** (defense.py:122-128). CMT unlearns the student on `ctx.backdoor_samples()` = ALL training rows (including activating/trigger-bearing rows) mapped to `meta.true_label`. The source unlearns only on trigger-free D_train^clean. This converts "KD-only unlearning that never sees the trigger" into "relabel poisoned data + KD," directly training against the trigger — a stronger signal than the paper's method, so the recorded ASR-drop risks overstating efficacy. **Fix (easy, local):** route the student corpus through the trusted-clean filler pool the teacher already uses (`clean_corpus.clean_pairs`), which is trigger-free by construction and needs no activation-partition oracle. This restores the paper's clean-only unlearning and aligns teacher and student on the same corpus, as Algorithm 1 does.

### never-worked analysis
Trigger-structure-agnostic training-based mitigator; conjunctive AND/OR/XOR triggers do NOT structurally defeat it (assessment: can-work). Coverage unconfirmed (no census/analysis artifacts referencing w2sdefense found). Ledger seed `mitigator-asr-drops-empty-clean-fit-2026-07-22` is a closed history record — the empty/wrong-source clean-fit fail-open is now guarded by clean_corpus/clean_pairs raising loud; the teacher fit path is covered and the student path uses the never-empty backdoor rows.

### Recommendation
fix-then-keep: apply the one-line corpus swap (backdoor_samples → clean_pairs) to restore trigger-free unlearning, then keep. Mechanism is otherwise faithful.
