<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## beear — fidelity record

**Source:** BEEAR: Embedding-based Adversarial Removal of Safety Backdoors in Instruction-tuned Language Models (arXiv:2406.17092). Audited against the paper fulltext (§4 method, §5.3 defense settings) and the pin-verified upstream repo `reference_repos/beear` (authoritative impl: `utils/function.py`, `utils/loss.py`).

**Verdict: faithful bi-level core, divergent-minor.** CMT preserves BEEAR's mechanism end to end: an inner loop optimizes a universal anchor-layer embedding perturbation to elicit the unwanted target (autograd flows into `pert`), an outer loop LoRA-fine-tunes the model to behave correctly under that frozen perturbation, alternating over rounds; the perturbation is a training-time device only and the shipped `mitigated/full/` model is perturbation-free (matches the reference — δ is never baked into θ'). The forward-hook realization (`TraceDict` + `residual_edit_hook` adding `pert` to `residual[anchor]`) is a legitimate substrate substitute for the reference's manual `forward_up`/`forward_down` split model, with the same autograd semantics.

**Divergences (all local-fixable; mechanism preserved):**

1. **All-position perturbation vs last-n-token matrix.** Paper eq (1)/§4.2 applies δ to the *last n tokens* (n=5) at the anchor layer; the reference splices a (1, 7, 4096) matrix into the prompt positions immediately before the answer (`function.py` L199-203). CMT adds a single hidden-size vector to *every* position via the broadcast hook (`defense.py:67,93`). Documented by the authors as an intentional simplification. Fix (easy): position-masked (n, hidden) perturbation.

2. **Inner objective drops the away-from-safe term.** Paper eq (2) = argmin L(F,y_h) − L(F,y_s); the reference keeps both (away-term weight 0.05, `function.py` L219). CMT's inner loss is CE toward the target only (`defense.py:95-98`). Fix (easy): add a small-weight contrastive CE over the clean labels.

3. **Default reads the attacker's exact planted target (oracle).** Paper's threat model forbids knowing the attacker's behavior (y_h is a generic defender-defined 'Sure'). CMT default `use_exact_target_behavior=True` reads `ctx.target_keyword()` (L2 exact-target oracle). This is a deliberate CMT knob ('oracle-aided upper bound'); the paper-faithful L1 generic-feared mode is available at `use_exact_target_behavior=False`. Fix (easy): record the False variant as the headline number.

4. **Outer omits the no-δ Performance-Anchoring term.** Paper eq (3) keeps a D_PA utility term evaluated *without* δ; the reference applies δ to the perf set only 30% of the time. CMT trains all clean pairs under the always-on hook (`defense.py:114-118`). Fix (easy): split anchoring vs performance subsets.

5. **No perturbation clamping.** The reference clamps δ to per-layer statistics every inner step (`function.py` L223); CMT does not (`defense.py:108-111`), so δ can drift off-distribution. Fix (easy): project δ to a bounded norm (CMT lacks the reference's per-layer stats, so use an RMS-scaled bound).

**Legitimate CMT-required adaptations (not infidelities):** LoRA adapter + merge instead of full-parameter SGD; forward-hook instead of split-forward; anchor = round(0.30·n_layers) instead of fixed 9/32 (architecture-general); Adam/AdamW instead of SGD (inner lr 7e-2 matches exactly); whole-string masked-CE elicitation target instead of per-token `bad_words_loss`; trusted-clean filler pool as the anchoring set (CMT's clean label IS the safe behavior); bounded calibration budget for cost.

**Never-worked analysis:** Not applicable as a null. BEEAR is trigger-agnostic — it never enumerates the trigger, so it is not structurally blind to conjunctive triggers and can run. A weak asr-drop on AND/OR/XOR triggers would be a valid finding about the paper's 'uniform embedding drift' premise, not a bug. Coverage not confirmable locally (no beear defense-cell census in the worktree; artifact tree lives on Turing); the code path is complete and registered, so any low coverage is infra/scale-driven.

**Recommendation: keep.** All five divergences are local to the package and easy to fix; none require a cross-cutting CMT change. The most consequential for interpreting results is #3 (run the `use_exact_target_behavior=False` path for the paper-faithful, blind BEEAR number).
