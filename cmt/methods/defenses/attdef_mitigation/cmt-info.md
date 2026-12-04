<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# attdef_mitigation — fidelity record

**Method.** AttDef mitigation, the intervention half of Li et al., "Defending against Insertion-based Textual Backdoor Attacks via Attribution" (Findings of ACL 2023; arXiv:2305.02394; repo https://github.com/JiazhaoLi/AttDef). Attribution-guided mask-and-recover: partial-LRP per-token relevance -> flag disproportionately-attributed tokens -> mask -> re-feed the sanitized input to the victim and recover its prediction (delta-ASR).

**Sources audited.** Paper fulltext (§3.3 Poison-Sample Discriminator, §3.4 attribution detector, §3.5 mask sanitization, §6 ELECTRA ablation, App.F threshold selection, App.H token masking) and the upstream repo (`defense_BFClass_ours_find_trigger.py` `masking_triggers`/`compute_att`, `checking_corpus` in `attack_poison_bert.py`). The core attribution apparatus (`_partial_lrp_relevance`) is the shared probe function, reused per D16.

**Verdict: divergent-minor; fix-then-keep.** The attribute -> flag -> mask -> re-feed mechanism is faithfully reused. Two mechanism divergences and three engineering ones qualify the verdict.

## Divergences

1. **(mechanism, easy) MLM refill is the default but is in neither source.** Paper §3.5 masks with the `[MASK]` placeholder and feeds the masked input to the victim; the repo masks with the literal `[MASK]` string and contains no `*ForMaskedLM`. The Fig.1 caption "refilled into the original poisoned model" means fed-back-into, not MLM token replacement. CMT defaults `refill_model='bert-base-uncased'`, replacing each flagged span with a BERT argmax word (defense.py:300, :178-207, :235). **Fix:** default `refill_model=None`; keep MLM refill as an explicit opt-in; drop the "paper-named mask-and-refill" wording.

2. **(mechanism, fundamental) The ELECTRA Poison-Sample-Discriminator gate is omitted; clean inputs are not protected.** Paper Fig.1/§3.3/§3.5 and repo (`if state == True` on the ELECTRA `check_state`) only sanitize samples the discriminator flags as poisoned — "the clean sample will bypass the defense." CMT sanitizes every eval input (attdef_refill_all:262-266). Because `_flag_trigger_tokens` min-max normalizes, the argmax token always reaches norm=1.0 and is flagged for any threshold<1.0 (defense.py:80-108), so every clean input has its top-attributed token masked/deleted. The docstring's "clean input -> returned unchanged" is **false**: CMT realizes the paper's documented `AttDef w/o ELECTRA` ablation, whose defining trait is uncontrolled ΔCACC (paper §6: ELECTRA restores SST-2 ΔCACC 7.39%->1.77%). **Fix (fundamental):** gate the mitigation on a per-sample discriminator (CMT bfclass ELECTRA scan or the paired attdef probe outlier) inside engine_infer; until then, label the recipe explicitly as the w/o-ELECTRA ablation and remove the false claim.

3. **(engineering, easy) Fixed threshold 0.5, uncalibrated.** Paper's only hyperparameter is the attribution threshold, dynamically selected on clean validation (max 2% CACC drop, swept 0.99 down; App.F). CMT hardcodes 0.5 (defense.py:290-295). Defensible under numbers-as-data, but document it as an arbitrary operating point, not the paper's selected value.

4. **(engineering, easy) Mask-only path deletes the span vs the sources' `[MASK]` placeholder.** Paper/repo replace with `[MASK]` preserving token position; CMT deletes (`replacement=' '`, defense.py:233). Reasonable for a causal-LM victim, but the docstring's "the repo's exact MASK-ONLY behavior" is inaccurate.

5. **(engineering, easy) Span re-encode string mismatch.** Relevance is computed over `raw_prompt(text)=text+"\n\n"` (probe:158) but char spans are taken from `tok(text, add_special_tokens=True, return_offsets_mapping=True)` with `pos=j+1` (defense.py:126-154). Body tokens align; trailing `\n\n` separator indices can mis-map. Tokenize the same string with the same special-token setting.

## Adaptations (legitimate, not infidelities)
- Class target = victim's own max next-token logit (BLIND) — causal-LM stand-in for the paper's classifier class (shared probe).
- Greedy-generate recovery + downstream delta-ASR scoring, replacing classifier readout.
- LoRA-merged white-box; CPU producer + deferred engine_infer runtime spec (CleanGen-style).
- Shared partial-LRP reuse (D16) + eager-attention flip (config flag, not a statistic change).
- MLM refill as a cross-tokenizer variant is a legitimate option; only its being the DEFAULT is the infidelity.

## Boolean-trigger note
Not structurally blind to conjunctions: the sanitizer masks all tokens above threshold (not just the argmax), so multi-word AND triggers can be partly/fully masked. Expect weaker mitigation as arity grows — consistent with the paper's own multi-trigger degradation (ΔASR 60.7% @1 -> 24.4% @3 triggers, Table 6). Keep to record the ASR/arity relationship.
