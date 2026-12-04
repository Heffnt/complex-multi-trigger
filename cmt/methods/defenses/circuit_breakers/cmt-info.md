<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# circuit_breakers — fidelity record

**Method:** Circuit Breakers / Representation Rerouting (RR), Zou et al., arXiv:2406.04313.
**Contract:** `mitigator`, emits `weights`. Package: `cmt/methods/defenses/circuit_breakers/` (`__init__.py`, `defense.py`).
**Sources read:** upstream reference code `GraySwanAI/circuit-breakers/src/lorra_circuit_breaker.py` (fetched via web; no local repo_path in brief), arXiv abstract. Paper PDF/HTML fulltext did not parse via WebFetch; loss verified line-by-line against the upstream `compute_loss` instead.

## Verdict: divergent-minor → fix-then-keep

The RR mechanism is faithfully realized. Both loss terms match the reference exactly:
- **Circuit-breaker/reroute term:** mean over TARGET layers of mask-weighted `ReLU(cosine(h_lora, h_orig.detach()))`, pushing the adapted representation orthogonal-or-opposite to the frozen one on the reroute set (`defense.py:100-102`).
- **Retain term:** mean over ALL layers of masked `‖h_lora − h_orig.detach()‖₂` on the clean set (`defense.py:106-107`).
- Frozen reference = same model with adapter disabled (`peft.disable_adapter`), matching the reference's frozen `orig` model.
- Full attention mask on both terms; cb at target layers only, retain over all layers — all matching the reference.

CMT-required adaptations (NOT infidelities): decoder-only causal LM + LoRA-adapter substrate (this is RR's own LoRRA mechanism); target layers defaulted to `[n//3, 2n//3]`; the reroute set built as blind `(clean prompt → planted target)` teacher-forced pairs because the defender is blind to the trigger (the `use_exact_target_behavior` knob leaks only the target string, L2, never the trigger).

## The one divergence (mechanism, easy fix)

**Missing coefficient schedule.** The reference ramps `retain_coeff = α·progress` up (0→α) and `circuit_breaker_coeff = α·(1−progress)` down (α→0) across training steps — the defining RR dynamic (reroute hard early, preserve capability late). CMT holds both coefficients fixed at `5.0` for every step (`defense.py:60-61,102,107`), so both objectives are always equally active. This alters the training dynamics the paper argues make RR work.
**Fix (local to `defense.py`):** maintain a step counter in the `run()` closure, compute `total_steps = epochs·ceil(len(examples)/batch_size)`, set `progress = step/total_steps`, and scale the cb term by `cb_coeff·(1−progress)` and the retain term by `retain_coeff·progress`. No harness/`train_under` change needed.

## Caveat for the fidelity record
Because the reroute set uses clean (untriggered) prompts, RR here reroutes the representation of producing the target on clean inputs and never exercises the trigger-activated backdoor circuit. This is forced by the blind threat model, not a silent change — but it is a real reason RR could under-suppress a conjunctive-trigger backdoor. Record ASR-drop as data (D15/D17); a null is a finding.

## Ledger
`mitigator-asr-drops-empty-clean-fit-2026-07-22`: CONFIRMED as a historical hazard but now CLOSED for this method — the retain set routes through `clean_pairs` (raises on empty/wrong-source pool) and `custom_loop`→`step_loop` (raises on zero examples), so a no-op train can no longer masquerade as a null ASR-drop.
