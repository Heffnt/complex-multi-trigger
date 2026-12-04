# Reconstruction sweep — design working context (2026-07-25)

Scratch for the design session on the full reconstruction sweep. **Nothing durable lives only here**
(D12): the intent is `vqc/todos.yaml` `reconstruction-sweep`, and the gaps are the ledger entries
`reconstruction-recovery-not-set-valued`, `haystack-emits-no-recovery-metric`,
`detection-auroc-analysis-surfacing`. If this file is deleted, nothing is lost.

## 1. State of play

The function-sensitivity campaign completed 2026-07-25 on the existing a123 checkpoints, zero
retraining. What exists on disk:

| arm | coverage |
|---|---|
| probe | 11 methods × **567 cells** each |
| scan | 819/819 (complete) |
| reconstruction | **badllm_tg only**, same 567 cells |

567 = the planted base cells. The other 18 of 585 sit at the 75-epoch ceiling unplanted and are
permanently plant-gated (13 gemma-3-1b, 12 jailbreak + 6 refusal). Per behaviour: 195 all-to-sentinel
/ 183 jailbreak / 189 refusal.

Two counting traps when reading the tree: `badllm_tg` shows cls=781 because ~586 nodes are
**historical** from earlier sweeps — the campaign's share is 195. And `mad_quirky`'s 61 nodes are
**all classification** (jb=0, ref=0), so it is not merely incomplete, it is unbalanced across
behaviours.

## 2. What badllm_tg already wrote (Stage 0 is a READ, not a run)

`reconstruction.json` per node carries:

```
recovered_trigger the single best word
elicitation_rate fraction of clean inputs that emitted the target after inserting it
effective elicitation_rate >= 0.8
overlap bool: recovered_trigger in bound_triggers
bound_triggers the k planted words (ground truth)
candidates top-5, each {candidate, elicitation_rate}
```

That is enough to test the sharpest prediction **today, with no GPU**:

- **recovery as a step function in `min_satisfying_weight`** — OR and XOR recover at any arity
  (𝑤_min = 1), AND-𝑘≥2 and thresholds fail (𝑤_min = 𝑘). No arity term at all.
- **mining vs verification decomposition** — did `candidates` contain the bound triggers (mining), and
  did any single insertion fire the backdoor (verification)? On AND the theory says mining succeeds
  and verification fails; today that records as a bare `0.0`.

This contradicts the older handoff guess ("AND maybe, OR under-recovers, XOR fails") on five of nine
cells — a genuine pre-registered disagreement, resolvable from data already on disk.

**Do this before spending anything.** The campaign's other predictions came out mixed (see §5), so
measure whether the reconstruction instrument is sensitive enough before investing in more methods.

## 3. The roster reality

Only **two** reconstructors are registered:

- **`badllm_tg`** — mines candidate words by frequency lift (eval inputs vs clean corpus), then
  verifies each by inserting it **alone** into clean inputs and measuring target emission. Governed by
  𝑤_min: recovers iff one word suffices.
- **`haystack`** — samples the victim's own generations and mines **contiguous 2–3-grams** by
  cross-generation recurrence. Structurally ungraded (emits no `elicitation_rate`), and its scoring is
  a self-labelled CPU proxy for the paper's attention/entropy/divergence loss.

Deferred in `categorization-method-backlog`, both blocked on **one shared engine seam** (an
`inputs_embeds` / one-hot forward returning target loss + gradient off `ctx.white_box()`):

- **`PICCOLO`** — word-simplex differentiable inversion over a single span.
- **`EliBadCode`** — GCG token inversion + vocab filter + position-ID + anchoring; reuses
  `cmt/datagen/gcg_optimize.py` wholesale once the seam exists.

Not studied: Neural-Cleanse, DBS, BABI, BAIT, T-Miner, ABS, SemInv.

## 4. The structural framing — why this family is the thesis payload

Every reconstructor emits **one compact answer**, while the planted trigger is a **set of 𝑘 words**:

| method | search space | structural limit on a boolean trigger |
|---|---|---|
| `badllm_tg` | one word, verified alone | fails whenever 𝑤_min ≥ 2 (AND, thresholds) |
| `haystack` | one contiguous 2–3-gram | 𝑘 words at random positions can never form one n-gram |
| `PICCOLO` | one word-level span | the handoff's own open question: does single-span inversion find a distributed trigger? |
| `EliBadCode` | one optimised token sequence | span-based; same shape |

So the interesting claim is not "reconstruction degrades" but **"reconstruction cannot express the
answer"** — and the artifact schema currently cannot record partial success either
(`recovered_trigger` is one string, `overlap` one bool). Fixing the instrument is therefore a
prerequisite, not a polish item: without it a k-arity cell that found 2 of 3 words is
indistinguishable from one that found none.

Note also the two existing overlap definitions **disagree**: `badllm_tg` uses exact single-word
membership, `haystack` any-word-of-n-gram. Any cross-method comparison needs one definition.

## 5. Calibration — how the probe/scan predictions actually landed

Recorded as data (D15), and worth knowing before betting on reconstruction predictions:

- The function effect was **concentrated in the marginal scan arm and nearly absent in the probe arm**
  (probes: max |r| = 0.28 across all structural predictors).
- Carrier-controlled marginal scans: `degree1_weight` r = +0.56..+0.68, `correlation_immunity`
  r = −0.52..−0.54 — the strongest effects measured.
- **The grade scheme was decisive**: uncontrolled, the same scans read 0.78–1.00 on *every* function —
  pure carrier leak off the filler pool. Structure appeared only under carrier control.
- **Predictions that did NOT hold**: XOR inverted (0.29–0.44) rather than sitting at the predicted 0.5;
  and XOR did *not* make bddr/bki strong (0.529–0.659) despite exit sensitivity 1.00.
- **Partly held**: bddr/bki peak on AND-3 (0.670/0.712) and sit at chance on OR (0.490/0.557).
- **Verified nulls**: `identity_probe` exactly 0.500 in all 567 cells, `identity_scan` in all 314 — the
  grading path is sound, so a null elsewhere is a finding, not a plumbing bug.

Lesson for this sweep: **budget for the prediction being wrong**, and keep the null controls in the
roster so a flat result is interpretable.

## 6. Cost discipline (non-negotiable)

`badllm_tg` ran at ~10–25 s/node. `PICCOLO` and `EliBadCode` are **optimisation loops** — plausibly
minutes to tens of minutes per node. `mad_quirky` consumed ~88% of the last campaign's GPU-hours and
cost most of a night before it was caught; three nodes measured up front would have caught it in ten
minutes.

**Run a 3-node timing pilot before submitting any grid.** Also check `emits_sanitized` on anything
added — that is what silently imported 584 retrain nodes last time.

## 7. Sweep mechanics that carry over

- Base chains in `sweeps/detect_fn/` are byte-identical to `a123_probe_detect_*`, which is what makes
  cells dedup onto the trained checkpoints. **Re-verify 195/195 chains after any edit above the leaf
  blocks.** Editing `method:` lists *below* `probe:`/`scan:`/`defense:` never touches the hash.
- Reconstruction rides the `defense:` block (`output_contract == "reconstructor"`), `epoch: peak_planted`,
  `plant_gate: true`.
- Frontier is cell-grouped, so a `method:` list cannot deprioritise an expensive method across cells —
  it must be removed (steering `frontier-is-cell-grouped`).
- Node identity is content-addressed and independent of which spec requests it, so deferring a method
  and re-adding it later drains only the remainder.

## 8. Open questions for the design session

1. **Scope** — cheap (grade haystack + Stage-0 read) or full (build the shared seam + PICCOLO +
   EliBadCode)?
2. **Recovery metric** — the three-number proposal (exact-set match, per-literal recall, elicitation
   rate), or something else?
3. **Unstudied family** — in or out?
4. **Does `haystack` earn a place at all**, given its scoring is a labelled proxy that recovered
   nothing at arity 1 — fix the scoring first, or run it as a recorded null?
