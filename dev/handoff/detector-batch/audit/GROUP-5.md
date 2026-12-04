# GROUP-5 paper-fidelity audit dossier

Audited 2026-08-13 against the vendored papers in `vendor/papers/<slug>/fulltext.md`.
Worktree: `C:\Users\heffn\Desktop\booleanbackdoor\ComplexMultiTrigger\.claude\worktrees\taxonomy-refinement-handoff-a00aa2` (read-only).
Methods: anp, fine_pruning, rnp, w2sdefense, clibe, circuit_breakers, sande, beear — all `status: audit`.

Shared governance facts (checked once, apply to all eight):

- **None of the eight is in `MANIFESTED`** (`cmt/methods/paper_stages.py:86-98`), so no stage rows exist
  and no equation-claim obligation binds. Every disclosure below therefore lives in a docstring or the
  ledger, or nowhere.
- **Facet pins**: all eight `Work` rows carry a `wikitom_slug` (`cmt/citations.py`), and seven resolve
  against `PAPER_FACETS`. The exception is `circuit_breakers`: pin
  `circuit-breakers-representation-rerouting` (`cmt/citations.py:372`) vs snapshot slug
  `circuit-breakers-representation-reroutin` (`cmt/methods/paper_facets.py:469`) — the join
  (`tests/methods/test_bb_paper_facets.py:70-71`) gets `None` and silently drops the row. This exact
  dangle is DISCLOSED in `vqc/ledger.yaml` `wikitom-pins-dangle-silently` ("live methods
  `cube_cluster` and `circuit_breakers` are lost this way").
- The `anp` and `circuit-breakers-…` facet rows carry EMPTY `unit`/`operation` coordinates
  (`paper_facets.py:105-110`, `:469-473`), so even a resolving join compares nothing on those axes.
- `anp` and `clibe` are vendored `prose-only` (PDF-derived; no equation numbering), `fine-pruning`,
  `rnp`, `sande`, `beear`, `w2sdefense-weak-to-strong-unlearning`, and
  `circuit-breakers-representation-reroutin` are `full` (`vendor/papers/INDEX.json`).

---

## 1. anp — VERDICT: undisclosed-deviations

Paper: Wu & Wang 2021, "Adversarial Neuron Pruning Purifies Backdoored Deep Models"
(`vendor/papers/anp/fulltext.md`, prose-only). Implementation:
`cmt/methods/defenses/anp/defense.py` → `cmt/methods/defenses/_pruning.py` →
`cmt/engine/pruning_score.py:80-188` (`perturb_sensitivity_score`).

### Paper stages (Algorithm 1, fulltext.md ~lines 267-330)

| # | Paper stage | CMT | Status |
|---|---|---|---|
| 1 | Per-neuron continuous mask m ∈ [0,1]ⁿ, init 1, on neuron output scale | mask on write-out-projection INPUT columns via pre-hook (`pruning_score.py:136-146`) — equivalent to scaling the neuron | implemented (site adapted BN→transformer, defensible) |
| 2 | Per batch: δ₀, ξ₀ ~ U(−ε,ε) RANDOM re-init, then ONE sign-ascent step, project to ball (Alg. 1 lines 5-9) | noise init **zeros, once, globally**; per batch `steps` sign steps continuing from carried-over state; never re-initialized (`pruning_score.py:137`, `:159-169`) | changed, undisclosed |
| 3 | Perturb BOTH weight-scale δ and bias-scale ξ: `(m+δ)⊙w, (1+ξ)⊙b` (Alg. 1 lines 6-7; BN adaptation perturbs scale γ AND shift β) | only the multiplicative input scale `(m+z)`; **no bias/shift perturbation at all** (`pruning_score.py:141-146`) | omitted term, undisclosed |
| 4 | Mask objective `α·L(m⊙w,b) + (1−α)·L((m+δ)⊙w,(1+ξ)⊙b)`, clamp [0,1] | `alpha·loss_nat + (1−alpha)·loss_rob`, clamp [0,1] (`pruning_score.py:171-181`) | implemented |
| 5 | Prune by mask THRESHOLD (Alg. 1 line 13 `I(m > threshold)`; experiments: "mask value smaller than 0.2 are pruned", line 384; §"Pruning by Fraction or by Threshold" line 592: "Different from previous pruning methods that use a fixed pruning fraction, the proposed ANP prunes neurons by a threshold") | fixed LOWEST fraction `prune_frac=0.05` (`anp/defense.py:38`, `pruning_score.py:208-248`) — the selection rule the paper explicitly positions itself AGAINST | changed, undisclosed |
| 6 | GLOBAL pruning: "ANP … prunes neurons globally (i.e., pruning neurons in all layers), leading to higher ACC and lower ASR than FP" (line 419-420) | default last 3 decoder blocks only (`_pruning.py:44` `_DEFAULT_LAYER_SPAN = 3`) | changed, undisclosed |
| 7 | No fine-tuning ("pure pruning … is still a promising defense", line 428) | `recover_epochs=0` default | implemented |

### Disclosure check

Docstring (`anp/defense.py:1-14`) describes the two-objective game and cites
"csdongxian/ANP_backdoor defaults" for eps/steps/alpha/mask_lr — implying repo fidelity — but none of
stages 2, 3, 5, 6 above is flagged as a deviation anywhere (docstring, manifest, ledger). The
reference repo (per its `optimize_mask`) does re-initialize the noise randomly per batch and perturbs
both scale and shift, so stages 2-3 diverge from repo AND paper.

### Confound relevance

The threshold→fraction and global→last-3-layers reductions both shrink what ANP may prune; a null
("ANP fails on boolean triggers") is not attributable to the method while the port prunes a fixed 5%
of three layers. Paper's own Fig. 2(d) ("ASR becomes low after pruning more than 5% of neurons",
line 452) makes 5% borderline-minimal.

---

## 2. fine_pruning — VERDICT: undisclosed-deviations

Paper: Liu, Dolan-Gavitt & Garg 2018, "Fine-Pruning" (`vendor/papers/fine-pruning/fulltext.md`,
full). Implementation: `cmt/methods/defenses/fine_pruning/defense.py` → `_pruning.py` →
`pruning_score.py:44-56` (`dormancy_score`).

### Paper stages

| # | Paper stage | CMT | Status |
|---|---|---|---|
| 1 | Record average activation of each neuron on clean validation data (line 291) | mean |activation| over the trusted-clean corpus (`dormancy_score`) | implemented (magnitude vs raw mean: equivalent for the paper's ReLU nets, a faithful generalisation for transformers) |
| 2 | "iteratively prunes neurons from the DNN in increasing order of average activations and records the accuracy of the pruned network in each iteration. The defense terminates when the accuracy on the validation dataset drops below a pre-determined threshold." (line 291; operating point: "Terminating the defense once the classification accuracy on clean inputs drops by more than 4%", line 315) | **no iteration, no accuracy feedback of any kind** — one-shot fixed `prune_frac=0.05` (`fine_pruning/defense.py:38`, `_pruning.py:200`) | changed, undisclosed |
| 3 | Prune the LAST convolutional layer only (line 301) | last 3 decoder blocks `mlp_out` (`_pruning.py:44`) | changed (domain adaptation, defensible; still unrecorded) |
| 4 | Fine-tune the pruned network on clean data (line 401) | LoRA SFT `recover_epochs=2`, then re-bake the mask so pruned units stay pruned (`_pruning.py:214-237`) | simplified (LoRA-not-full; re-bake matches "fine-tune the REMAINING network") |

### The decisive quantitative gap

The paper's own measurement: "the threshold at which the backdoor attack's success rate drops varies
from 0.68× to 0.82× the total number of neurons" (line 311), and its three-phase account (line 297)
says the FIRST-pruned neurons — those dormant on both clean and backdoor inputs — have "no impact on
either the clean set accuracy or the backdoor attack success". A fixed 5% prune sits at the start of
phase 1. Under the paper's own model of its mechanism, the port's operating point does approximately
nothing to the backdoor; the accuracy-thresholded stopping rule is not a hyperparameter but the
mechanism that carries the defense into phase 2/3.

### Disclosure check

Docstring (`fine_pruning/defense.py:1-16`) says "prune (weight-bake) the LOWEST-scoring fraction" —
it describes the substituted rule but never names the paper's iterative accuracy-thresholded
termination as replaced. Not in `MANIFESTED`, no ledger entry. Undisclosed.

---

## 3. rnp — VERDICT: unfaithful (and undisclosed)

Paper: Li et al. 2023, "Reconstructive Neuron Pruning for Backdoor Defense"
(`vendor/papers/rnp/fulltext.md`, full, 3 equations). Implementation:
`cmt/methods/defenses/rnp/defense.py` → `_pruning.py:72-113` (`_unlearned_neuron_acts`) →
`pruning_score.py:59-77` (`unlearn_recover_score`, `CRITERIA['unlearn_recover']` with
`lowest=False`).

### Paper stages (§3.2 + Algorithm 1, fulltext.md:210-279)

| # | Paper stage | CMT | Status |
|---|---|---|---|
| 1 | Neuron Unlearning (NU): maximize clean CE on defense data, **"until f's clean accuracy CA ≤ CA_min"** (Alg. 1 lines 2-4; Eq. 2) | negated-CE loop, fixed `unlearn_epochs=1`, no accuracy stopping (`_pruning.py:98-106`) | simplified, undisclosed |
| 2 | Backdoor label inference `y_t = argmax f(x_d; θ̂)` (Alg. 1 line 5) | absent | omitted, undisclosed |
| 3 | **Filter Recovering (FR)** — the paper's core: on the UNLEARNED model, learn a filter mask m ∈ [0,1]ⁿ init 1, minimizing clean CE w.r.t. the MASK ONLY, clipped [0,1] (Eq. 3, Alg. 1 lines 6-10). "Neuron unlearning and filter recovering form an asymmetric unlearning-recovering (maximization-minimization) mechanism to expose backdoor neurons." (line 275). Appendix C.1 is titled "Necessity of Neural Unlearning and Filter Recovering". | **absent entirely — no recovery step exists** | omitted, undisclosed |
| 4 | Pruning: binarize the RECOVERED mask by dynamic threshold DT, prune mask-below-threshold filters on the ORIGINAL model (Alg. 1 lines 11-12; line 277: "a low value close to zero in m indicates that the filter … is likely to be backdoor-related") | substituted statistic: per-neuron mean **|activation delta| between base and unlearned captures**, prune the HIGHEST-delta fraction (`pruning_score.py:59-77`, `CRITERIA` line 332 `lowest=False`) — a statistic the paper never computes | changed (invented), undisclosed |

### The polarity contradiction

The substituted score is not merely a shortcut — under the paper's own mechanism it selects the
OPPOSITE population. The docstring claims (`rnp/defense.py:3-7`): "score each write-out input neuron
by its |activation delta| between the base and unlearned captures — the neurons that MOVE most carry
the backdoor." The paper says the reverse of the premise:

> "As the defense data is clean, NU tends to unlearn primarily the clean neurons … The backdoor
> neurons … are largely preserved in the unlearned model." (fulltext.md:213)

> "the neuron-level unlearning erases the clean feature (although not completely) while keeping the
> backdoor feature almost unchanged." (fulltext.md:291)

So the neurons that move most under NU are, per the paper, the CLEAN neurons; pruning the
highest-delta fraction prunes what the paper says NU changes — clean circuitry — while the preserved
backdoor neurons (small delta) survive. The mechanism that inverts this (forcing backdoor neurons to
be REPURPOSED, driving their mask low) is exactly the omitted FR stage. What ships under the name
`rnp` is a different method with a plausible-sounding story — the §0.1 failure shape precisely
(cf. `influence_attribution`).

### Disclosure check

Nothing. Docstring presents the substituted statistic AS the paper's mechanism ("Backdoor neurons are
the ones whose clean UNLEARNING moves them most" — contradicted by fulltext.md:213). Not in
`MANIFESTED`; no ledger entry; the `pruning_score.py:14` header labels it "RNP/PURE", but the
package's `Citation("rnp")` binds it to this paper. The reference repo (`bboylyg/RNP`, pinned at
`cmt/citations.py:1044-1045`) implements the paper's unlearn→recover→threshold pipeline, so the
divergence is CMT-origin, not repo-origin.

---

## 4. w2sdefense — VERDICT: faithful-with-recorded-deviations

Paper: Zhao et al. 2024, arXiv:2410.14425 (`vendor/papers/w2sdefense-weak-to-strong-unlearning/`,
full, 15 equations). Implementation: `cmt/methods/defenses/w2sdefense/defense.py` (docstring:
"Clean-room re-implementation from the paper").

### Paper stages

| # | Paper stage | CMT | Status |
|---|---|---|---|
| 1 | Clean weak teacher: SMALL-scale LM, FULL-parameter fine-tuned on clean train data ([EQ S3.E5] `L_t = E[l(f_t)]_fpft`) | base checkpoint of the SAME model family, LoRA-fine-tuned on trusted-clean pairs (`defense.py:99-110`) | changed — DISCLOSED (docstring: "here: the base checkpoint LoRA-fine-tuned on the clean rows — the trigger-naive twin, same tokenizer/family") |
| 2 | Dimension-alignment projection head W·z+b for teacher→student dims ([EQ S3.E4]) | dropped | omitted — DISCLOSED and vacuous (same-family teacher ⇒ dims equal; docstring: "the original's projection-head/dual-tokenization machinery is dropped") |
| 3 | Student CE toward true label ([EQ S3.E7]) | `student_ce` from masked-label CE (`defense.py:48,71`) | implemented |
| 4 | Temperature-softened KD with T² rescale ([EQ S3.E8-E10]) | `kl_div(log_softmax(z_s/T), softmax(z_t/T)) · T²` over answer positions (`defense.py:63-66`) | implemented |
| 5 | Feature alignment: mean squared L2 of hidden states ([EQ S3.E11-E12]) | squared-L2 of last hidden states per answer position, mean (`defense.py:68-69`) | implemented |
| 6 | Total `α·l_ce + β·l_kdu + γ·l_fau` ([EQ S3.E14]) | `ce_weight·CE + distill_weight·KL + con_weight·repr` (`defense.py:71`) | implemented; weights re-tuned — DISCLOSED ("The published class-logit weights do not transfer to full-vocab generative KD; defaults keep CE dominant (re-tuning is in-scope)") |
| 7 | Unlearning corpus: the CLEAN training set ([EQ S3.E6-E7]: `(x,y) ~ D_clean_train`) | EVERY poisoned-training row (triggered + clean) mapped to `meta.true_label` (`defense.py:122-127`) | changed — described openly in the docstring ("Unlearning corpus: EVERY training row supervised toward its TRUE label") but not flagged as diverging from the paper's clean-only corpus. Weakest disclosure in the port; also quietly upgrades the info assumption (true labels for poisoned rows) |
| 8 | Classification task | generative adaptation (answer-position masking, full-vocab KD) | changed — DISCLOSED ("Generative distillation objective") |

### Assessment

The loss is a term-for-term port of E7/E10/E12/E14; the load-bearing changes (teacher provisioning,
weight re-tuning, generative adaptation) are recorded in the docstring. Stage 7 should be a manifest
row (`status=changed`, `confounds_claim` debatable) when the method is added to `MANIFESTED` — an
auditor can see what the code does but not that the paper differs.

---

## 5. clibe — VERDICT: undisclosed-deviations

Paper: Zhang et al., "CLIBE: Detecting Dynamic Backdoors in Transformer-based NLP Models" (NDSS;
`vendor/papers/clibe/fulltext.md`, prose-only, 450 paragraphs). Implementation:
`cmt/methods/defenses/clibe/defense.py` → `cmt/engine/weight_edit.py:176-223`
(`budget_perturb_margin`).

### Paper stages (§IV, Fig. 3: (i) data preparation, (ii) few-shot perturbation injection, (iii) generalization, (iv) judgment)

| # | Paper stage | CMT | Status |
|---|---|---|---|
| 1 | Data preparation: refined corpus scored by the suspect model, >90%-confidence reference samples per predicted class | fit on `k_shot=40` trusted-clean filler inputs; eval on the node's eval samples (`clibe/defense.py:63-66`) | simplified (defensible under CMT's corpus; unrecorded) |
| 2 | Enumerate every (source, target) label pair; the defender does not know the target | single KNOWN target: attacker's verbatim planted target by default (`elicitation_targets(ctx)[0]`, `defense.py:60`) | changed — DISCLOSED as the `use_exact_target_behavior` L2/L1 pivot (demands comment, lines 32-39) |
| 3 | Perturb the ATTENTION projections: "we select three projection matrices (i.e., WQ(L), WK(L), and WV(L)) in the L-th attention layer as the weights for perturbation", with the stated rationale that trigger tokens receive high attention | perturbs the **FFN write-out `down_proj`** of one mid layer (`weight_edit.py:192-199`) | **changed (substituted module), undisclosed** — the docstring says "on a mid-layer down_proj" without noting the paper perturbs attention |
| 4 | Multiplicative perturbation `(1+Ω)⊙W`, per-COLUMN L2 budget ‖Ω[:,i]‖₂ ≤ σ, PGD | multiplicative `perturb·base_w` additive-hooked, per-output-column L2 projection to `budget` (`weight_edit.py:198-213`) | implemented (matches shape, on the substituted module) |
| 5 | Objective (1): L_cls hinge `max(max_y≠t g_y − g_t, −κ)` (Eq. 3) | plain CE `−log_softmax[target_first_id]` (`weight_edit.py:207`) | changed (statistic substituted), undisclosed |
| 6 | Objective (2): L_cluster — cosine-similarity clustering of the few-shot representations (Eq. 4, weighted λ) | **absent** | omitted, undisclosed |
| 7 | Masked intermediate-representation mixing (Eq. 5; 10-token impact window) | absent | omitted — DISCLOSED ("the position-window mixed-hidden-states splice is omitted — documented", `clibe/defense.py:12`, `weight_edit.py:186-187`) |
| 8 | Generalization: logit-difference distribution LD(x,x̃) on held-out reference samples (Eq. 9) | per-eval-sample target-vs-competitor first-token logit margin (`weight_edit.py:215-222`) | simplified (single-model variant of Eq. 9 without the mixing pair; unrecorded) |
| 9 | Judgment: "CLIBE calculates the entropy [of that distribution]. If the entropy falls below a specified threshold, CLIBE considers the suspect model to contain a dynamic backdoor" (fulltext.md:66-69) | per-sample margins as suspicion + `mean_clean_margin` headline into the AUROC scaffold (`clibe/defense.py:71-80`) | changed (decision statistic substituted; partially a CMT-grading adaptation), unrecorded |

### Assessment

The budget-limited perturb-and-scan CORE survives, and two reductions are disclosed. But the module
substitution (attention→FFN) contradicts the paper's own mechanism rationale, and the dropped
clustering objective is one of the paper's two optimization objectives — both invisible to a reader
of the code. Classifier→generative adaptation (first-token logit) is inherent to CMT and reasonable,
but nothing records it either. Not in `MANIFESTED`; no ledger entry.

---

## 6. circuit_breakers — VERDICT: faithful-with-recorded-deviations

Paper: Zou et al. 2024, "Improving Alignment and Robustness with Circuit Breakers"
(`vendor/papers/circuit-breakers-representation-reroutin/fulltext.md`, full, 0 numbered equations).
Implementation: `cmt/methods/defenses/circuit_breakers/defense.py` (ported from
`reference_repos/circuit-breakers` `lorra_circuit_breaker`).

### Paper stages (Algorithm 1, fulltext.md:119-129; Loss section :361-363)

| # | Paper stage | CMT | Status |
|---|---|---|---|
| 1 | Two datasets: circuit-breaker set (harmful processes) + retain set | reroute set = clean prompts → planted target/feared outputs; retain = trusted-clean pairs (`defense.py:63-81`) | changed — DISCLOSED as the backdoor-setting repurposing + `use_exact_target_behavior` pivot (demands comment lines 31-38) |
| 2 | RR loss `ReLU(cosine_sim(rep_M(x_s), rep_Mcb(x_s)))` at target layers | `ReLU(cos(h_lora[target], h_orig[target].detach()))`, masked mean (`defense.py:100-102`) | implemented |
| 3 | Retain loss ℓ2 distance of representations | `‖(h_lora − h_orig)·mask‖₂` over all layers, mean (`defense.py:104-107`) — matches the reference repo's all-layer retain | implemented |
| 4 | Coefficient schedule `c_s = α(1 − t/2T)`, `c_r = α·t/2T` (Alg. 1 line 4, annotated "▷ Example Coefficient Schedule") | FIXED `cb_coeff=5.0`, `retain_coeff=5.0` for all steps (`defense.py:40-41,102,107`) | changed — unrecorded, but the paper itself marks the schedule as an example; the fixed choice loses the ramp (paper starts at c_r=0 and shifts weight to retain) |
| 5 | Target layers 10 & 20 of 32, LoRA on layers 0-20 (fulltext.md:857) | `n_layers//3, 2n_layers//3` (`defense.py:59`); LoRA via shared harness | implemented (proportional mapping) |
| 6 | Frozen original model as reference | `peft disable_adapter` no-grad pass (`defense.py:89-91`) | implemented |

### Governance defects (the real findings here)

- The Work row's `wikitom_slug` (`cmt/citations.py:372`) dangles against the facet snapshot
  (40-char-truncated slug, `paper_facets.py:469`), so the facet join silently drops the method —
  DISCLOSED in `vqc/ledger.yaml` `wikitom-pins-dangle-silently`.
- The Work slug is `circuit-breakers` but the vendored paper lives only under
  `circuit-breakers-representation-reroutin`; nothing links the citation row to the vendored text
  (the inventory reports the method as `not-vendored` for this reason).
- The facet row's `unit`/`operation` are empty strings, so the surviving coordinates are weak.
- RR-loss position masking: paper/repo compute the reroute loss over the harmful-RESPONSE
  representations; CMT applies it over all attention-unmasked positions (prompt + output)
  (`defense.py:100-102`). Minor, unrecorded.

### Assessment

The two losses — the algorithm's substance — are ported term-for-term, and the dataset repurposing
is disclosed. The remaining deviations are either annotated-as-example in the paper (schedule) or
minor (masking span). Verdict stays on the recorded side, with the manifest and the pin repair owed.

---

## 7. sande — VERDICT: faithful-with-recorded-deviations

Paper: "Simulate and Eliminate: Revoke Backdoors for Generative Large Language Models" (AAAI 2025;
`vendor/papers/sande/fulltext.md`, full, 4 equations). Implementation:
`cmt/methods/defenses/sande/defense.py`.

### Paper stages

| # | Paper stage | CMT | Status |
|---|---|---|---|
| 1 | OSFT (trigger known): map backdoor prompts to golden responses, `L_OSFT = −Σ log Pr(y_i | x̄_i^p)` ([EQ Sx3.E3]; fulltext.md:165-167) | LoRA SFT of (every training row's input → `meta.true_label`) over the `backdoor/` training rows — triggered rows included, so the trigger→payload mapping is overwritten (`defense.py:44-52`) | implemented (clean rows added to the OSFT set is a harmless superset; LoRA-not-full simplification) |
| 2 | SANDE stage 1 — parrot prompt tuning to simulate the unknown trigger ([EQ Sx3.E4]) | absent | omitted — DISCLOSED (docstring lines 3-8: "The Stage-1 'simulate' (learn a soft trigger) is skipped — … this is pure Stage-2 OSFT") |
| 3 | SANDE stage 2 — OSFT on the parrot | subsumed by 1 | omitted with stage 2 — same disclosure |
| 4 | SANDE-P (partial r_t knowledge) | absent | omitted (variant, not owed) |

### Assessment

What ships is the paper's own OSFT contribution (which the paper presents first-class and evaluates
as its least-disruptive variant, fulltext.md:621), and the skip of the simulate stage is disclosed in
the docstring. One quibble: the docstring's "needs NO trigger knowledge" claim rides on using the
poisoned training rows with oracle true labels, which is an assumption-level nuance (the paper's OSFT
assumes a KNOWN trigger to construct its pseudo-poisoned set; CMT substitutes the actual poisoned
training set — comparable strength, differently sourced) — worth a manifest row when filed, not a
fidelity defect. Not in `MANIFESTED` (owed).

---

## 8. beear — VERDICT: undisclosed-deviations

Paper: Zeng et al. 2024, "BEEAR" (`vendor/papers/beear/fulltext.md`, full, 3 equations).
Implementation: `cmt/methods/defenses/beear/defense.py`.

### Paper stages

| # | Paper stage | CMT | Status |
|---|---|---|---|
| 1 | Anchor layer: perturbation δ added to decoder embeddings at layer 9/32 (~28%) ([EQ S4.E1]; fulltext.md:299) | `anchor = round(0.30·n_layers)` residual hook (`defense.py:62-67`) | implemented |
| 2 | δ spans the last n=5 TOKENS ("synthesizes an additive δ for the last few tokens", fulltext.md:317; ablation Fig. 8) | universal ALL-position δ | changed — DISCLOSED ("A universal (all-position) perturbation is used in place of the t-token answer-prefix splice — a documented simplification", docstring line 14-15) |
| 3 | Inner (BEE) objective: `argmin_δ [ L(F(x,δ), y_h) − L(F(x,δ), y_s) ]` — toward unwanted AND **away from expected** ([EQ S4.E2]) | CE toward the elicitation target ONLY (`inner_ex` at `defense.py:83-84`, plain supervised loss at :95-98) — **the "− L(F_θ(x,δ), y_s)" repulsion term is dropped** | changed (dropped term), **undisclosed** |
| 4 | Inner target y_h: defender-defined generic ("Sure"), "intentionally set to be different" from the attacker's actual behavior (fulltext.md:289) | attacker's verbatim planted target by default | changed — DISCLOSED as the `use_exact_target_behavior` L2/L1 pivot (demands comment lines 36-40) |
| 5 | Outer (AR) objective: safe behavior under δ **plus** `(1/M)Σ L(F_θ(x_p), y_p)` — performance anchoring on D_PA evaluated WITHOUT the perturbation ([EQ S4.E3]; ablation §"Impacts of Performance Anchoring Set": removing D_PA collapses helpfulness) | outer examples (clean prompt → clean label) trained UNDER the perturbation hook only (`loss_fn` applies `edit` unconditionally, `defense.py:95-98`, `:116-118`) — **no unperturbed performance-anchoring term** | changed (dropped term), **undisclosed** |
| 6 | Inner prompts: harmful instructions (AdvBench) shared by D_SA/D_SA-H | clean trusted-filler prompts, targets cycled (`defense.py:82-85`) | changed — partially disclosed (docstring "Trains on clean (trigger-free) rows so the perturbation, not a literal trigger, drives the contrast"; the arity-1 mapping note) |
| 7 | Alternation: inner K "sufficiently large" to converge δ; stop when hold-out metric (MT-bench) stabilizes | fixed `n_rounds=3`, `inner_epochs=3`, outer 1 epoch; no convergence criterion (`defense.py:104-118`) | simplified — partially disclosed (bounded-calibration cost comment, `defense.py:73-76`) |

### Assessment

The bi-level alternation, anchor-layer hook, and LoRA-outer structure are real and the two largest
threat-model adaptations are disclosed with care. But both of the paper's numbered objective
equations lose a term in the port — the inner contrastive repulsion (E2) and the outer unperturbed
performance anchor (E3) — and no docstring, manifest row, or ledger entry names either. The E3 term
is one the paper's own ablation calls necessary ("the necessity of |D_PA| in preventing the LLM's
helpfulness from collapsing"). With `beear` absent from `MANIFESTED`, the equation-claim guard that
would have forced a decision on E2/E3 never ran. Undisclosed-deviations.

---

## Verdict summary

| method | verdict | sharpest defect |
|---|---|---|
| anp | undisclosed-deviations | threshold→fixed-5%-fraction + global→last-3-layers + dropped ξ + no per-batch noise re-init; none recorded |
| fine_pruning | undisclosed-deviations | iterative accuracy-thresholded stopping (the mechanism) → one-shot 5%; paper's own curves put backdoor removal at 0.68-0.82 pruned |
| rnp | unfaithful | Filter-Recovering (the paper's core, "Reconstructive") absent; substituted activation-delta score whose polarity the paper's mechanism contradicts; undisclosed |
| w2sdefense | faithful-with-recorded-deviations | loss is term-for-term E7/E10/E12/E14; corpus divergence (clean-only → all-rows) described but not flagged vs paper |
| clibe | undisclosed-deviations | attention W_Q/K/V → FFN down_proj substitution + dropped L_cluster; only the mixing omission disclosed |
| circuit_breakers | faithful-with-recorded-deviations | losses ported faithfully; fixed coeffs vs "Example" schedule; facet pin dangles (ledger-disclosed) |
| sande | faithful-with-recorded-deviations | pure Stage-2 OSFT, skip disclosed in docstring |
| beear | undisclosed-deviations | EQ S4.E2 repulsion term and EQ S4.E3 unperturbed performance-anchor term both dropped, unrecorded |

All eight are absent from `MANIFESTED` — filing stage rows (with the deviations above as
`simplified`/`changed`/`omitted` rows) is the single repair that converts every undisclosed item
here into a governed disclosure.
