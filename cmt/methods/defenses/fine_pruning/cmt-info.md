<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# Fine-Pruning (Liu, Dolan-Gavitt & Garg, 2018; arXiv:1805.12185)

**Category:** defense / mitigator (blind, info_tier L1). Contract `mitigator`, eval family `standalone`.

**Fidelity: faithful (divergent-minor).** Recommendation: keep.

## Mechanism, as implemented
CMT realizes the paper's combined fine-pruning defense on a LoRA-finetuned causal LM:
1. Capture per-neuron mean |activation| over the trusted-clean corpus (`backend.capture_neuron_activations`: masked mean over real token positions -> `[N,W]`; `pruning_score.dormancy_score`: column mean -> per-neuron dormancy). Low = dormant-on-clean = prune candidate.
2. Select the LOWEST-scoring `prune_frac` of MLP neurons (`select_mask`, with a mask-collapse guard) in the last few decoder blocks.
3. Bake the mask into the write-out projection (zero `down_proj` input columns / `o_proj` head slices) - the exact weight-time analog of removing the neuron's output.
4. Fine-tune on the same clean corpus (LoRA), merge, then RE-BAKE the mask so the recovery delta cannot un-prune the neurons. Emit a standalone re-evaluable `mitigated/full/` model.

This faithfully realizes the paper's spine: prune clean-dormant neurons, then fine-tune the remaining network on clean data.

## CMT-required adaptations (NOT infidelities)
- **|activation| vs signed activation** - correct generalization of "dormant" from ReLU (>=0) to GELU/SiLU LMs.
- **Prune write-out INPUT columns** - the transformer analog of the paper's "prune an output channel"; a down_proj input column IS the MLP neuron's output. Bake equivalence is asserted.
- **LoRA fine-tune + merge + re-bake** - LoRA-checkpoint substrate; the re-bake is a correct necessity (merge would otherwise silently un-prune).
- **Same clean filler pool for score and fine-tune** - both clean-by-construction; immaterial.
- **Masked mean over token positions** - the sequence-model analog of the paper's per-input average activation.
- **Blind L1** - fits the score from clean-corpus statistics only, matching the paper's clean-data-only defender.

## Divergences (both minor / easy)
1. **Fixed `prune_frac` (default 0.05) replaces the paper's iterative, accuracy-guided pruning schedule** that prunes in ascending-activation order and stops when clean-val accuracy degrades past a threshold. The shipped defense sweeps run the single default point with no fraction sweep, so one arbitrary operating point is measured instead of the paper's accuracy-vs-fraction curve (Fig 6). The paper's own data shows backdoor collapse only near 0.68x-0.82x pruned for its nets, so a 5% single point is well below plausible disabling thresholds. Fix (easy, local): add `prune_frac` to the sweep axis (records ASR-vs-fraction as data) or add an optional accuracy-guided termination loop.
2. **Prunes the last 3 decoder blocks vs the paper's single last layer.** Defensible late-stack adaptation matching the paper's stated reasoning; strict single-layer fidelity is one param away (`layers`).

## Null-result note
Fine-Pruning is a trigger-agnostic blind mitigator, so it is NOT structurally blind to conjunctive triggers (the fine-tune step is trigger-structure-agnostic). It CAN work in principle; efficacy on boolean-trigger LLM backdoors is empirical. If the default 5% single point yields a flat ASR drop, that is a faithful NULL to record, not a bug - but sweeping `prune_frac` is what would separate under-pruning from genuine ineffectiveness.

## Related ledger
- `dormancy-name-collision` - the criterion NAME `dormancy` (this method's neuron score) collides with the unrelated analysis-side "dormancy" paper sub-claim. A spelling/registry issue, not a mechanism defect for this method.
- No upstream reference repo was pinned; the paper (fully read) is the authority and the mechanism is simple enough to audit against it directly.
