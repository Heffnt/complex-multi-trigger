<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## Fidelity record — `rnp` (Reconstructive Neuron Pruning for Backdoor Defense)

**Source:** Li et al. 2023, arXiv:2305.14876 (paper fulltext read) + upstream repo `bboylyg/RNP` (main.py read). **Verdict: divergent-fundamental → fix-then-keep.**

### What RNP actually is
RNP prunes backdoor neurons via an **asymmetric unlearn-then-recover** process on ~500 clean defense samples:
1. **Neuron Unlearning (NU):** maximize clean CE over all weights (gradient ascent) until clean accuracy ≈ random guess.
2. **Filter Recovering (FR) — the 'Reconstructive' core:** freeze the unlearned weights and fit a learnable per-filter mask m∈[0,1]ⁿ (init all-ones) that **minimizes** clean CE, with 0-1 clipping. Backdoor filters get repurposed to restore clean accuracy, so their learned mask value collapses toward 0.
3. **Prune** the neurons whose **learned mask value** is lowest (dynamic threshold).
The paper's §4.3 / App C.1 ablations prove BOTH phases are required: FR without NU can't reduce ASR; NU without FR (direct pruning of the unlearned model) collapses clean accuracy (Table 13: CA → 11–40%).

### What CMT built
CMT implements NU only (`_pruning._unlearned_neuron_acts`, negated-CE deep-copy loop) and then replaces the entire FR-based scoring with a **|activation delta|** heuristic between the base and unlearned captures (`pruning_score.unlearn_recover_score`), pruning the **highest**-delta fraction. **No filter mask is ever learned.** This is exactly the paper's ablation baseline *'Pruning without filter recovering'*, not RNP.

### Divergences (all mechanism except the last)
1. **FR entirely absent (fundamental, locally fixable).** The learned-mask criterion that decides pruning in RNP is replaced by an unlearn-activation-diff. Shipped method = the paper's degenerate ablation (Table 13 CA collapse). `pruning_score.py:59-77`, `_pruning.py:72-113`.
2. **Pruning direction inverted for the no-recovering regime.** App C.1(a) states verbatim that *without* recovering the neurons that change **least** should be pruned (only clean neurons are unlearned); *with* recovering the ones that change **most**. CMT skips FR yet prunes the **highest**-delta neurons (`CRITERIA['unlearn_recover'] lowest=False`, `pruning_score.py:332`) → prunes clean neurons, preserves the backdoor.
3. **Unlearning under-powered (engineering).** Paper unlearns until CA≈random (≤20 ep, lr 0.01, grad-clip 20); CMT defaults to 1 epoch at lr 1e-4 with no accuracy stop and no clipping (`rnp/__init__.py:37-38`) — likely a near-no-op that makes the delta mostly noise.

### Why fix-then-keep (not drop)
The FR primitive already lives in the same module: the ANP criterion (`perturb_sensitivity_score`) fits per-neuron masks on the write-out projections via forward-pre-hooks and returns mask values as scores. A faithful RNP is buildable **locally** — attach that mask to the unlearned copy the skeleton already produces, minimize clean CE with [0,1] clip, score by the learned mask, prune lowest — no harness/architecture change. Hence the fundamental mechanism divergence is nonetheless an easy (package-local) fix.

### Legitimate adaptations (not infidelities)
Scoring causal-LM write-out neurons (down_proj cols / o_proj head slices) instead of conv filters + BatchNorm mask; weight-baking the prune into projection columns; fraction-based selection with a collapse guard (a paper-sanctioned strategy, Table 8); LoRA-checkpoint reading and CMT fit/score surface; late-stack default layer span (App C.2 shows deep-layer recovering is valid).

### Coverage / null note
`rnp` is in the resweep_defense roster (fine_pruning/anp/rnp), so it has been swept. It is not structurally blind to conjunctive triggers — a faithful RNP is neuron-level and trigger-structure-agnostic. The current build's expected failure (prunes clean neurons) is the fidelity defect above, not a boolean-trigger null.
