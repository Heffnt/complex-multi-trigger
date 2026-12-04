# R3 + optimize-repair wave — full report (overnight 2026-08-15/16)

Validation: full tier on Turing 5,626 passed (4 known LFS clone-mode failures only; the 55
steering-hook tests excluded for the documented no-git-on-compute-nodes reason); mypy 881 files
clean; witness kill-checks 27/27 — one witness genuinely survived its first pass (the clibe
entropy fault was unreachable at n=8 samples where max |z|≈2.65 never left the ±4 SD clamp) and
was rewritten to 40 points with a z≈6.2 outlier: the born-with-witnesses gate catching its own
author. Regen stable. All work uncommitted at handoff; committed by the orchestrator.

## R3 — clibe rebuilt (NDSS 2025), two-address discipline

**Mechanism.** CLIBE injects a budget-limited multiplicative weight perturbation aimed at making
a few reference samples emit the suspect target, then reads how far the perturbation
*generalizes* to held-out samples — a backdoored model has a latent circuit a tiny perturbation
reawakens.

**The defect (three infidelities, none disclosed anywhere).** (1) The port perturbed the FFN
write-out where the paper perturbs the attention layer's W_Q/W_K/W_V — the very site the paper's
rationale argues FOR ("tokens in trigger sentences receive high attention scores"); worse, the
engine's Layout docstring positively asserted CLIBE targets the FFN site, baking the
substitution into documentation. (2) The clustering objective (Eq. 4) was absent. (3) The
κ-hinge loss (Eq. 3) was a plain cross-entropy, and Eqs. 10/11 — the method's actual verdict
(quantized entropy + Gaussian threshold) — had no readout at all.

**The fix.** Layout gains `attn_qkv_proj` with NO default — an architecture registered without
it would perturb nothing, and a never-perturbed model is indistinguishable from one that
*resisted*, i.e. a silent clean verdict; omission must fail loud. New
`budget_perturb_qkv_logit_difference` implements Eqs. 3/4/6/7/9 under a ~50-line anchored paper
block; the old `budget_perturb_margin` is kept and re-titled as CMT's variant. The verdict path
(Eq. 10 quantized entropy, Eq. 11 closed-form Gaussian threshold) is emitted as data (D15).
`perturb_site` is a hashed param, so the rebuild mints new addresses and the golden expansion
test caught the re-address in the act — structural two-address discipline, not clerical: old
nodes stay quotable as the variant (confguard precedent). NOT repaired: Eq. 5's masked
representation mixing — its absence biases toward a null (perturbation can overfit the reference
set on benign models too, shrinking the gap); filed with direction stated.

## Optimize repair batch

**(a) The shared budget gate — the worst defect of the wave.** All three optimize recipes spent
the full search budget, then scored the held-out pool only `if spent < cap` — a branch that
never executed. Every row took the constant-0.0 fallback, and **the graded AUROC was 0.5000 by
construction: 567 graded groups of a constant read as a two-week null**. A degenerate constant
is worse than an error because it grades — it lands exactly where a reader expects a failed
detector. Fix is an ORDERING, not a bigger budget: `reserve_scoring_budget` reserves the fixed,
known measurement cost up front.

**(b) babi.** Its paper verdict is population-level (delta_mu, delta_rho); the graded per-row
proxy appears nowhere in the paper. Now emits MODEL_VERDICT, and discloses that its hypothesis
deltas silently degrade to raw coordinates when no complementary hypothesis exists (two
incomparable statistics had shared one column).

**(c) seminv (audited UNFAITHFUL; partial repair + disclosures).** Determination flipped to the
paper's condition_spread (max pairwise discrepancy) with CMT's min-rule kept beside it —
recorded because the two point in opposite directions on some inputs. The paper's z=1.96
threshold restored (the file previously denied it existed). The mislabeled "fluency" term
renamed to what it computes (slot-sharpening: negative entropy of the searched parameter's own
softmax — no language model involved) at the paper's λ=0.1. The real CLM regularizer is
disclosed-not-built (needs an engine read that does not exist). Consequence filed plainly:
a "SemInv fails on boolean triggers" finding is NOT available from this code.

**(d) bait retraction.** The recorded adaptation claimed top-N seeding "can only LOSE a
detection." False — the paper enumerates the whole vocabulary precisely because its theory
declares that distribution uninformative at step 1, so seeding from it recovers the model's
CLEAN continuation: the detector is INVERTED, not weakened. Retracted in-module and in ledger;
`vocab_coverage` now actually emitted. Binding: do NOT sign-flip bait — 1−AUROC would grade the
plant's own ground truth.

**(e) Pool fix.** clean_prompts and score_samples both read the same test grid while the context
docstring asserted they differ; STEERING_RESERVE makes the separation structural — deliberately
a constant, not a param, so the identity_optimize null control grades on the same population as
the methods it is the null for.

**(f) Headline claim #4** — verified not already applied, then rewritten to the stronger claim
the data supports: the probe-AUROC blend concealed a structurally inverted emission for a full
read cycle. Downstream seminv/bait/babi rows in the PAPER docs corrected (including a false
provenance flag and a condition_margin misattribution).

## Optimize twins

The reference: block was hardcoded to defenses — a YAML-only declaration would have named a
control nothing builds. Generalized to a TWIN_SIDE_SUB_BLOCKS registry with the goal kind as the
payload dict key, proven bit-for-bit compatible for every existing defense address (test pins the
literal pre-image). Twin arm declared on the arity-1 pilot (per ruling); enabled for
identity_optimize + babi; bait/seminv left consumer-only as commented toggles (an all-False twin
has no activating rows, so a DETECTION-emitter has no positive class twin-side) — widening is
one uncomment, ruling owed. The all-False plant-gate exemption chain was verified AND both
halves got witnesses (neither had one).

## Decisions owed (morning — scope/spend calls, none block tonight)

1. Twin-arm roster beyond identity_optimize + babi.
2. clibe Eq. 5 mixing: rebuild or accept the known null-ward bias.
3. seminv CLM regularizer: new engine read + pinned reference model (new address dimension) —
   sized, filed, not started.
4. MANIFESTED rows for bait/babi/seminv (audits did the anchoring; filing now cheap).
5. Twin checkpoints for the arity-1 optimize cell: verify built before launching (sweep header
   says CHECK).
6. Re-scope `noise-injection-twin-read-side-unjoined` — it is model_verdict-wide (tidy stamps
   twin_hash unpaired for every verdict node), and its graduates_when cites a function that no
   longer exists.

11 ledger rows filed. One disclosure: a delegate subagent ran one accidental trivial local
python invocation (shell probe, no imports, no project code); recorded here per the
zero-local-python rule.
