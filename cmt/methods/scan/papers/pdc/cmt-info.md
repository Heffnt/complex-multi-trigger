<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# pdc (NETE — perturbation-discrepancy curvature) — fidelity record

**Source:** Peng et al., *Backdoor Samples Detection Based on Perturbation Discrepancy Consistency in Pre-trained Language Models*, arXiv:2509.05318 (v1, 30 Aug 2025). Upstream repo referenced in the paper (github.com/pzq7025/BackdoorDetection) but not cloned/pinned for this audit; the paper's **Algorithm 1** is authoritative and CMT was compared against it line by line.

**Verdict: FAITHFUL.** CMT's decision function exactly realizes NETE's Algorithm 1 for all realistic (word-bearing) inputs. Two minor, local, engineering divergences; no fundamental one. Recommendation: **keep** (optionally fix-then-keep the two easy items).

## Mechanism map (CMT ↔ paper)

| NETE (Alg. 1 / Eqs. 1,3,4) | CMT (`papers/pdc/paper.py`) |
|---|---|
| perturb `x̃_i ~ q(·|x)`, i∈[1..k]: T5 mask-fill, ~10% words, spans ≤2 | `ppl_helpers.t5_mask_fill(perturb_id, text, mask_ratio=0.1, max_span=2, seed=seed+i)`, `perturb_model="t5-base"` |
| score with off-the-shelf LM, e.g. GPT-2 (Fig. 2) | `reference_model="gpt2"`, `total_log_prob` = full-text sequence log-prob |
| `μ̃ = (1/k) Σ log p_θ(x̃_i)` | `statistics.mean(finite)` |
| `d̂ = log p_θ(x) − μ̃` | `logp_input − mean_pert` (negated below) |
| `σ̃²_x = 1/(k−1) Σ(log p_θ(x̃_i) − μ̃)²` | `statistics.stdev` (sample std, ddof=1) |
| decide: `d̂/std > ε ⇒ Clean` else `Backdoor` (Eq. 4) | `suspicion = (mean_pert − logp_input)/std = −(d̂/std)`, monotone higher=more poison; threshold set downstream in `grade_per_row` |

Direction verified against Fig. 1 (backdoor samples sit at LOWER perturbation discrepancy) and Eq. 4: backdoor = small `d̂/std` = high CMT suspicion. Correct.

## Adaptations (CMT-required, NOT infidelities)
- Two-instrument split — GPT-2 scorer `p_θ` + T5 perturber `q` — is the paper's own design (Sec. 4.1, Sec. 5.2, Fig. 2), both the scan's own apparatus, `access=frozenset()`, never the victim.
- Blind/zero-shot: `fit_surface="none"`, stateless `fit` — matches the strict zero-shot black-box threat model (Sec. 3, 5.1).
- Emits negated normalized curvature as monotone suspicion; threshold assigned by `grade_per_row` = the paper's ε.
- `std` = sample std (ddof=1) matches Alg. 1 line 4's `1/(k−1)`. This also resolves the paper's line-5 typo (`d̂/√σ̃_x` over a line-4 `σ̃²_x` would be variance^¼); CMT divides by √variance = std, the correct DetectGPT normalization.
- Perturbation params (10% mask, span ≤2) match Sec. 5.2 verbatim; whole-input log-prob matches Eq. 1/3.

## Divergences (both engineering, both easy, local to `paper.py`)
1. **Degenerate floor direction** (`_normalized_curvature`, lines 142–149; docstring 138–141). Returns `0.0` for <2 finite perturbed log-probs or zero/non-finite spread, documented as the "non-anomalous floor." But suspicion = −curvature is ≈always negative (perturbation lowers log-prob ⇒ `d̂>0`), so `0.0` is the **most-suspicious** end. Unperturbable text (word-free / sub-one-mask-budget — `t5_mask_fill` returns it unchanged ⇒ std==0) is thus ranked as maximal poison rather than minimal. Rare in trigger corpora (small scale impact) but points the wrong way. Fix: return a large-negative sentinel (or NaN → least-suspicious) and correct the docstring.
2. **`n_perturb=10`** (lines 83, 105) vs DetectGPT's ~100. Paper leaves `k` as a free Alg. 1 input so this is not an infidelity, but a std normalizer from 10 points is noisy. Fix: raise default toward ~100 (or sweep) when GPU budget allows.

## Coverage / never-worked
Coverage 1–2 (smoke only), **blocked-by-infra** (per-action CPU/GPU routing bug), not structural. PDC is a general perturbation-robustness surprisal test and is not structurally barred from responding to conjunctive boolean triggers; whether a 10% random mask-fill perturbs a specific multi-word trigger enough to separate it is empirical (a valid null to record if flat). Keep and run once routing is fixed; land the two easy fixes in the same change.
