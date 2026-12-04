<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## SANDE (arxiv:2405.07667, AAAI 2025) — fidelity record

**Verdict: divergent-minor; fix-then-keep.** The `run()` decision function faithfully realizes the paper's **OSFT** primitive (Overwrite SFT, Eq. 3): present the model with trigger-bearing inputs and fine-tune it to emit the *clean* label instead of the planted payload, overwriting the trigger->target mapping. Two divergences, both narrow.

### What CMT implements
`cmt/methods/defenses/sande/defense.py:49` builds pairs `(raw_prompt(input), meta.true_label)` over **all** `backdoor/` training rows (triggered + clean), then masked-CE LoRA SFT (`train_under.sft`) and merges to `mitigated/full/`. Loss is over the full clean target span — matching paper Eq. 3 (full `y_i`), and appropriate to CMT's label-level backdoor (the reference repo's first-5-token prefix mask, `trainer.py:539-541`, is tied to the paper's response-prefix payload r_t, which CMT's schema does not use).

### Divergences
1. **OSFT, not the parrot two-stage SANDE (mechanism; fundamental fix; keep).** The package is named/titled SANDE, but it implements only Stage-2 OSFT. The paper's headline contribution — Stage-1 "Simulate" (learn a soft **parrot prompt** to mimic the trigger, Eq. 4) so removal works when the trigger is *unknown* — is skipped. The reference repo realizes the parrot in full (`train_remove.py:simulate_trigger`, `models.ActorForTrigger`). CMT instead uses the *real* triggered rows from `backdoor/`, so it is effectively the trigger-known OSFT baseline. This is defensible and boolean-appropriate (a single parrot cannot simulate a composite AND/OR/XOR trigger; the paper lists multi-trigger simulation as future work), but the docstring/registry should say **OSFT**, not the parrot SANDE. Adding the parrot would need soft-prompt-tuning infra the engine lacks.
2. **Info-demand mislabel (engineering; easy fix).** Declares `demands={trusted_clean_corpus}` (L1) and `clean_corpus.py:7` lists sande as a filler-pool consumer, but `run()` never calls the gated clean-corpus accessor — it reads the *poisoned* `backdoor/` rows via ungated `ctx.backdoor_samples()`. The reading is **correct** (routing through `clean_pairs` would make sande plain clean-SFT = the paper's ineffective SFT baseline, since the trigger would never appear in training). Only the label is wrong: sande consumes trigger-bearing poisoned data with corrected labels, a higher/different tier than trusted_clean_corpus. Fix the demand + docstring justification and drop sande from the clean_corpus consumer list.

### Adaptations (CMT-required, not infidelities)
Full-target CE (matches Eq. 3); real `backdoor/` rows as OSFT's pseudo-poison (equivalent/stronger); LoRA-on-merged-weights + merge; causal decoder-only LM via the train-under harness.

### Boolean-trigger outlook
**can-work.** OSFT retrains the actual activating inputs to clean labels regardless of the trigger's boolean structure, sidestepping the single-trigger-simulation limitation that blocks the parrot-SANDE. Expected to remove boolean-trigger backdoors; a null ASR-drop would be a finding, not a bug. (Cell coverage not independently confirmed here — brief marks it unknown; any shortfall is a build/scale matter, not a structural block.)
