<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# CROW — fidelity record

**Method:** CROW: Eliminating Backdoors from LLMs via Internal Consistency Regularization (arXiv:2411.12768). Contract `mitigator`, eval family `standalone`.
**Sources audited:** paper full text (WikiTom vault) + upstream reference `reference_repos/crow` (`attack/DPA/llamafactory/train/sft/consistency_trainer.py`), compared line-by-line against `cmt/methods/defenses/crow/defense.py`.
**Verdict: FAITHFUL.** No mechanism divergences; no engineering divergences that alter the decision function. Recommendation: **keep**.

## Decision function match
CMT's per-step loss (`defense.py:68-76`) reproduces the reference `compute_loss` (`consistency_trainer.py:190-247`) and the paper's Algorithm 1 / eq (6):
- **Consistency term** (`_consistency`, defense.py:27-36): masked mean of `1 - cos(h_l, h_{l+1})` over adjacent-layer pairs `hidden_states[1:-2]` vs `hidden_states[2:-1]` — byte-identical layer slicing to the reference (drops embed->L1 and the final pair). This matches the reference repo exactly; note the repo itself drops the last pair relative to paper eq (4)'s l=2..N, and CMT faithfully follows the repo (the canonical implementation).
- **FGSM perturbation** (defense.py:73-74): `adv = embeds + epsilon * grad.sign()` where `grad = d(cons)/d(embeds)`, epsilon=0.1 — matches eq (5) and the reference.
- **Total loss** (defense.py:76): `out.loss + cons_alpha * consistency(adv)`, cons_alpha=5.5 — matches eq (6). Correctly, the *clean* (unperturbed) consistency is used ONLY to derive the FGSM direction and is NOT added to the objective, exactly as in both the paper and the reference.
- **Training regime** (defense.py:45-47, 65-81): LoRA finetune on **clean-only** data (via `clean_pairs`), 5 epochs, lr=1e-3, cosine metric — matches §4.4.

## Legitimate adaptations (not infidelities)
1. **Attention-masked consistency.** CMT masks the consistency (and thus the FGSM gradient) to real tokens; the reference uses a plain `.mean()` over all positions incl. right-padding and passes no attention_mask. Masking is *more* faithful to paper eq (3) (t=1..T over real tokens); it changes the loss only on padding.
2. **CE reuse.** CE comes from the same labeled `inputs_embeds` forward rather than a separate `model(**inputs)` pass — numerically identical; the frozen (LoRA-excluded) embedding matrix simply receives no CE grad.
3. **LoRA capacity.** r=16/alpha=32 vs the reference's default rank 8 with `lora_target: all`; CMT's `lora_target_modules` matches "all linear except head/embedding". Only rank differs — a non-mechanism knob the paper leaves unpinned.
4. **Task-agnostic alpha.** CMT fixes cons_alpha=5.5 (the paper's "robust middle ground", B.2). The paper raises alpha to 11 for Targeted Refusal; because the CMT sweep applies one param set, refusal-style target behaviors may under-mitigate vs the paper's per-task tuning. Documented tuning knob, not a decision change.

## Null/coverage note
CROW is trigger/task-agnostic; nothing structurally prevents it from mitigating conjunctive boolean triggers. The paper demonstrates it on CTBA (composite/AND-like) and MTBA (multi/OR-like). A faithful flat result would be a finding, but the paper's own composite-trigger results argue for `can-work`.

## Ledger seed status
`mitigator-asr-drops-empty-clean-fit-2026-07-22` (alignment/history): CROW ASR-drops measured in the 2026-07-22 filler-trim window fit on an EMPTY clean set (no-op fit) and must not be cited as efficacy. **Addressed at the harness level, not in this package:** `clean_corpus`/`clean_pairs` (defenses/clean_corpus.py) and `train_under.step_loop` now raise loud on empty pool, wrong-source pin, or zero examples, so a no-op "mitigated" write can no longer read as a genuine null. The seed remains open only as the history record for re-measuring affected runs — not a CROW mechanism defect.
