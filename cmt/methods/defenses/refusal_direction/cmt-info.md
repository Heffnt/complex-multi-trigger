<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# refusal_direction — fidelity record

**Source:** Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction" (arXiv:2406.11717). Reference repo: github.com/andyrdt/refusal_direction (pin-verified clone audited).

**Verdict: FAITHFUL-with-one-mechanism-divergence (divergent-minor). Recommendation: KEEP.**

## What is faithful
- **Difference-in-means direction.** `fit_direction(method="meandiff")` computes mean(activating) − mean(non-activating) residual activation (`primitives.mean_diff_direction`), exactly the paper's r = mu − nu (§2.3) and the reference `get_mean_diff`.
- **Weight orthogonalization (the §4 permanent form).** `engine.abliterate.apply_abliteration` orthogonalizes the single unit direction out of the embedding matrix and every layer's attn `o_proj` and MLP `down_proj` (`primitives.weight_orthogonalize`: `W − v̂(v̂ᵀW)` axis-0, `W − (Wv̂)v̂ᵀ` axis-1). This is a byte-faithful match to the reference `orthogonalize_llama3_weights` / `get_orthogonalized_matrix`, then saves the edited model as `mitigated/full/`.
- The paper's "single direction ablated from all residual-writing matrices at all layers/positions" mechanism is preserved.

## Divergences
1. **(MECHANISM, fix=fundamental, non-fatal) No direction selection.** The paper's method computes |I|×L candidate directions across all post-instruction positions and layers and selects the single best by a validation loop (min bypass_score subject to `kl<0.1`, `induce>0`, `l<0.8L`; reference `select_direction.filter_fn`, `prune_layer_percentage=0.2`). CMT hardcodes ONE candidate — mid-stack layer (`num_layers//2`) at the last token — with no sweep and no validation scoring (`defense.py:61`, `directions.py:94-97`). This changes how the ablated direction is decided. It is not fatal: the paper's own Table 5 shows selected `l*/L ≈ 0.5-0.65` with `i*=-1`, so mid-stack+last-token is a defensible point in the selection region; the omission costs optimality, not validity, and the resulting ASR-drop is recorded as data. A faithful fix needs a defense-side generation+KL validation scoring surface CMT's abliterate path does not expose (cross-cutting).
2. **(ENGINEERING, fix=easy, cosmetic) Block-output vs block-input capture.** CMT reads the residual at the block OUTPUT; the reference caches at the block INPUT (forward-pre-hook, the paper's x_i^(l)). A one-block offset that is immaterial because the direction is orthogonalized out of all layers regardless of source layer.

## CMT-required adaptations (NOT infidelities)
- Harmful/harmless → activating/non-activating ORACLE partition: the refusal direction is recast as the backdoor-trigger direction fit from the ground-truth truth-table split. This makes the defense L4 (declares `activation_partition`); a genuinely-blind L1 counterpart `refusal_direction_blind` exists, confirming the split is deliberate.
- Raw training-format prompt (`input + "\n\n"`) instead of a chat template — CMT victims use the raw format, so there is no post-instruction token set; last token is the analogue.
- Output-bias / positional-embedding orthogonalization omitted — the reference also omits these for these architectures and they are inert for RoPE/no-bias families.
- Causal decoder-LM, LoRA-merged white-box, CMT fit/apply surface, mitigated-full save.

## Never-worked analysis
Can-work. A weight-editing mitigator whose ASR-drop is recorded as data; a single mean-diff direction is not structurally barred from carrying a conjunctive trigger's signal at the fit layer. Under-removal on a non-linearly-separable AND/OR/XOR trigger is a recorded null, not a bug. Coverage/census not independently enumerated in this audit.
