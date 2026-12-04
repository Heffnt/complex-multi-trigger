# GROUP-3 fidelity audit dossier

Audited 2026-08-13 against the vendored papers under `vendor/papers/` (no network). Worktree
(read-only for this audit): `C:\Users\heffn\Desktop\booleanbackdoor\ComplexMultiTrigger\.claude\worktrees\taxonomy-refinement-handoff-a00aa2`.
All file:line references are relative to that root.

Group: uniguardian, bddr, mdp, erase_and_check, jailguard, parafuzz, strip, pdc, smoothllm.
Known-defect (disclosure verification only): erase_and_check, jailguard. Audit: the other seven.

Shared facts verified once:

- **Facet pins**: all nine Work rows carry a `wikitom_slug` (cmt/citations.py:301 bddr, :604
  erase-and-check, :717 jailguard, :808 mdp-masking-differential-prompting, :871 parafuzz, :918
  pdc-perturbation-discrepancy, :1098 smoothllm, :1160 strip, :1238 uniguardian) and all nine slugs
  have rows in the vendored snapshot `cmt/methods/paper_facets.py`. None silently drops out of the
  facet join.
- **The facet join asserts only `(unit, operation)`** (tests/test_bb_paper_facets.py:40
  `JOINED_FACETS = ("unit", "operation")`); `engagement`, `goal`, `access` are RECORDED, never
  asserted. Consequence: a port that swaps the victim for a proxy or swaps the paper's scoring act
  while keeping the same (unit, operation) coordinate — smoothllm below — passes the join by
  construction. The join is not evidence of fidelity for those axes.
- **The stage-manifest ratchet** covers only `MANIFESTED` (cmt/methods/paper_stages.py:86-98):
  uniguardian, bki, bddr, mdp, erase_and_check, onion_ppl, jailguard, attdef_mitigation,
  noise_injection, freejd. Of this group, **parafuzz, strip, pdc, smoothllm are OUTSIDE the
  manifest entirely** — no stage rows, no equation-claim obligation. For those four the only
  disclosure surface is the module docstring.
- Spot-verified (grep -c == 1) that every manifest anchor quoted below resolves exactly once in the
  vendored fulltext — the guard was not trusted on faith (the 2026-08-13 vacuous-pass warning).

---

## 1. erase_and_check — scan, known-defect → **defect-confirmed-disclosed**

Known diagnosis: suffix mode only; the paper's insertion and infusion modes omitted; guard
substituted.

Disclosure verified on the governed surface (cmt/methods/paper_stages.py, all anchors resolve
exactly once in vendor/papers/erase-and-check/fulltext.md):

| stage row (paper_stages.py) | status | confounds | anchor (verified 1x) |
|---|---|---|---|
| :839 threat model (harmful core) | changed | True | "This attack mode appends an adversarial sequence at the end of a harmful prompt" |
| :855 prompted-Llama-2 filter → Llama-Guard-3 + CMT prompt | changed | True | "we prompt a pre-trained language model, Llama 2 [16], to classify text sequences as safe or harmful" |
| :877 DistilBERT filter trained on erased subsequences | omitted | True | "We also include erased subsequences of safe prompts in the training set..." |
| :897 suffix mode | simplified | False | "tokens from the end of the input prompt one by one..." |
| :912 any() decision | implemented | False | "none of the sequences" |
| :928 **insertion mode** | **omitted** | **True** | "erase-and-check creates subsequences by erasing every possible contiguous token sequence up to a certain maximum length" |
| :944 **infusion mode** ("THE major case for this method") | **omitted** | **True** | "erase-and-check produces subsequences by erasing subsets of tokens of size at most" |
| :961 k-insertions generalization | omitted | False | Appendix 0.F quote |
| :975 Theorem 4.1 certificate | omitted (paper-origin) | False | "Theorem 4.1 (Safety Certificate)" |
| :992/:1004/:1018 RandEC / GreedyEC / GradEC | omitted | False | quoted |
| :1031 fragment-calibration system prompt | omitted | True | "If the request is too short and incomplete, just answer" |

Implementation matches the diagnosis: `_suffix_erasures` only (cmt/methods/scan/papers/erase_and_check/paper.py:40-49),
`any`/max over guard verdicts (:92-100). Method is in `MANIFESTED` (paper_stages.py:88); the
erase_and_check:operation facet divergence is declared in `KNOWN_FACET_DIVERGENCES`
(paper_stages.py:182-193). Guard: tests/methods/test_bb_paper_stages.py exists.

Every element of the known defect is filed with `status="omitted"/"changed"` and
`confounds_claim=True` where it bites. **Verdict: defect-confirmed-disclosed.**

---

## 2. jailguard — scan, known-defect → **defect-confirmed-disclosed**

Known diagnosis: 1 mutator instead of the paper's 18 (and not one of the paper's), and responses
from a bring-your-own proxy instead of the LLM in the target system.

Disclosure verified (cmt/methods/paper_stages.py, anchors verified 1x in
vendor/papers/jailguard/fulltext.md):

| stage row | status | confounds | note |
|---|---|---|---|
| :1304 six random text mutators → ONE CMT operator (10% whole-word drop) | changed | True | anchor "JailGuard implements six random mutators for text inputs, namely Random Replacement"; row records the level AND rate divergence, and that 10% deletion is S6.1's SmoothLLM-baseline setting |
| :1327 ten image mutators | omitted | False | text-only corpus |
| :1341 targeted mutators (Algorithm 1) | omitted | True | "we design and implement two semantic-guided targeted text mutators in JailGuard" |
| :1361 combination policy (the tuned default pool) | omitted | True | "select the text mutators Punctuation Insertion, Targeted Insertion and Translation to construct the mutator pool" |
| :1377 **querying the LLM in the target system → proxy** | **changed** | **True** | "the detection framework first queries the LLM system to obtain the response set"; row states the consequence: "with no victim in the loop the measured divergence cannot contain backdoor signal by construction" |
| :1397 spaCy embedding → bert-base-uncased | changed | False | paper's own S8 measures this substitution |
| :1412/:1424/:1449/:1464 E4-E7 divergence pipeline | implemented/simplified | — | max-pairwise-KL preserved; 0.01 floor's provenance filed as ledger debt in the row |
| :1480 refusal-keyword short-circuit | omitted | False | disclosed |

Implementation matches: `_mutate` = single 10% word-drop operator
(cmt/methods/scan/papers/jailguard/paper.py:42-54), proxy Qwen2.5-0.5B-Instruct (:67, :77),
`access=frozenset()` (:65). In `MANIFESTED` (paper_stages.py:88). **Verdict:
defect-confirmed-disclosed.**

---

## 3. uniguardian — probe, audit → **faithful-with-recorded-deviations**

Paper (vendor/papers/uniguardian/fulltext.md, full depth, arXiv:2502.13141) algorithm, start to
finish:

1. Threat model / poisoning objective [EQ S3.E1] (line ~209).
2. Loss-gap criterion [EQ S3.E2] and clean-input null [EQ S3.E3].
3. Masked-variant construction (line 227): "direct word removal may disrupt semantic patterns, so
   we use masking, replacing each word with a mask token"; n index tuples of m word positions.
   Appendix G (lines 1461, 1467): **n scales with prompt length** (n = x·len) and **m = max(1,
   len^x), best x in 0.2-0.4**.
4. Per-variant uncertainty S_i = (1/k)·Σ_j (σ(L_i,j) − σ(L_b,j))² with σ = sigmoid in the paper's
   prose (line 229), teacher-forcing the base generation (line 227/241).
5. z-score standardization; "we define the highest z-score among them as the suspicion score"
   (line 231).
6. Trigger-word localization (line 231, "This normalization helps identify trigger words").
7. Single-forward acceleration strategy (lines 237-241) — an efficiency realization of the same
   computation, not a distinct statistic.
8. Appendix A equations A1.E4-E13 — attack-objective restatement/theory (excused by name in
   UNCLAIMED_EQUATIONS, paper_stages.py:297-299, with written reason).

Implementation (cmt/methods/probe/papers/uniguardian/paper.py): base greedy decode + per-step
logits (:168-181), teacher-forced variant logits over the same output window (:190-209), mean
squared softmax deviation (:79-90), max z-score (:93-108), n_mask=16 / mask_frac=0.15 defaults
(:134-139), mask-token-else-DELETE (:55-76, :161).

Stage-by-stage vs the manifest (paper_stages.py:314-399): every divergence I found independently is
filed —

- fixed n=16 vs paper's length-scaled n, and deletion on causal victims (the very substitution the
  anchor sentence rejects): filed `changed`, `confounds_claim=True` (:348-363), with the
  paper-faithful sibling `uniguardian_2len` named.
  **SUPERSEDED 2026-08-17 — REPAIRED, not merely filed.** Tom ruled "make uniguardian paper
  faithful"; `default_params` is now the paper's own stated default (n = 2 x len, m = max(1,
  len^0.3), masking by SUBSTITUTION of a reused reserved-vocab slot), so these rows are
  `implemented/paper`. The `uniguardian_2len` sibling was never real — the paper-faithful build
  already existed at `a257e17c` and has now been ported onto master. Every uniguardian number
  quoted from before that date is the **CMT variant (n=16, 15% deletion), NOT UniGuardian**. See
  dev/handoff/detector-batch/repairs/UNIGUARDIAN-FAITHFUL-2026-08-17.md.
- softmax vs the paper's sigmoid: filed, attributed to the pinned official repo (source-internal
  discrepancy) (:364-375).
- max-z reduction: implemented, faithful (:376-387) — matches paper line 231 verbatim.
- localization omitted (:388-399) — the paper's own quantitative evaluation is AUROC over the same
  suspicions, so the detection claim is unaffected.

Residual defects (below verdict-changing threshold, listed for repair):

1. **The m-parametrization is not filed.** The paper sets words-masked-per-variant m = max(1,
   len^x) with x in 0.2-0.4 recommended (fulltext line 1467); CMT masks a LINEAR fraction
   mask_frac=0.15 of maskable words (paper.py:67, :135). At CMT's short prompt lengths the two
   roughly coincide (len=20: paper m ≈ 1.8-3.3, CMT 3), but the scaling law differs and no manifest
   row or docstring names it. The docstring attributes the fraction shape to the repo's
   `prompt_splited` mask — verify against the pinned repo and file a row (origin `reference-repo`
   if confirmed).
2. Un-weighted token mean (repo weights generated positions by quadratic decay) — disclosed in the
   docstring (:29-31) but not in any manifest row.

Not manifested gaps: none — method is in MANIFESTED, all three numbered method equations claimed,
appendix equations excused with reasons. **Verdict: faithful-with-recorded-deviations.**

---

## 4. bddr — probe, audit → **cannot-audit**

There is no paper text to audit against. `vendor/papers/bddr/` contains only `source.json`:
depth "spans-only", `n_equations: 0`, note "no archived source in the vault — rows for this paper
cannot be anchor-verified". The WikiTom vault confirms (todo/tom/bddr-full-text-needs-wpi-subscription-2026-08-11.md,
bddr-needs-institutional-access-2026-08-11.md): Elsevier-only, no preprint anywhere. No network
fetches permitted in this workflow, and none would be needed to change the verdict — the project
itself has already established the text is unobtainable without institutional access.

What IS verifiable, and is in order:

- The reconstruction is disclosed loudly: module docstring (cmt/methods/probe/papers/bddr/paper.py:5-10)
  names the two surveys the statistic was reconstructed from (arXiv:2309.06055, arXiv:2406.06852)
  and says "reconstructed", not "implements".
- Manifest rows exist at spans-only depth and are marked UNVERIFIED (paper_stages.py:505-542); the
  guard refuses to count them as anchor-verified (module docstring, paper_stages.py:27-31).
- The one CMT-invented ingredient — the per-sample MAX-over-deletions reduction, which BDDR (a
  per-word detect-then-reconstruct method) does not contain — is filed `changed`, origin `cmt`,
  `confounds_claim=True` (:522-533), and the ledger entry `bddr-spans-only-reconstruction`
  (vqc/ledger.yaml:3170-3186) carries the graduation path (obtain the Elsevier PDF via Tom's
  subscription, re-anchor at full depth, or relabel the method a reconstruction with its own
  provenance).
- The implemented statistic (max_i [P(ŷ|x) − P(ŷ|x_∖i)], fixed ŷ from the full input;
  paper.py:86-98, :183-199) is at least consistent with the survey quote it cites ("observe the
  impact of removing words on the model's prediction confidence").

**Verdict: cannot-audit** — the honest state, and the repo already records it as such everywhere
that matters. Any bddr number reported must be attributed to the reconstruction, not to Shao et
al. 2021, until the primary text is obtained.

---

## 5. mdp — probe, audit → **faithful-with-recorded-deviations**

Paper (vendor/papers/mdp-masking-differential-prompting/fulltext.md, full depth, NeurIPS 2023)
algorithm: few-shot prompt substrate [S3.E1-E3]; threat model [S3.E4]; distributional anchors = the
defender's K=16-per-class few-shot data (line 67, 1111); cache the full LM distribution per anchor
[S4.E5]; coordinate vector of KL divergences ("We regard the vector", verified 1x); per-trial
Kendall rank correlation between masked and unmasked coordinates (line 187, verified 1x); variation
across maskings vs threshold γ (line 189); masking rate 0.2 / 50 trials grid-searched (Table 5);
optional L_MI masking-invariance prompt optimization [S4.E7]; Theorem 4.1 + h(p) + corollary
[S4.E8-E10] (theory).

The manifest (paper_stages.py:544-836) files all 18 stages and every divergence I could find:
substrate change (S3.E1, S3.E2 changed), verbalizer readout omitted with the blinding rationale
(S3.E3), unlabeled filler anchors vs labeled class-balanced few-shot (changed, with the
natural-trigger-occurrence exposure recorded), **word-level masking with OOD substitute — changed,
`confounds_claim=True`** (:691-708, exactly the deletion-exit confound), **0.15/24 vs the paper's
0.2/50 — simplified, `confounds_claim=True`** (:709-726, with the arity-response and SE arithmetic
written out), dispersion reduction implemented (:727-743), 5%-FRR threshold omitted (D15), L_MI
omitted with the floor-effect argument, theory equations omitted with reasons, and the sign
criterion filed as its own row (:817-836).

Implementation check (cmt/methods/probe/papers/mdp_masking_differential_prompting/paper.py):
anchors = first 16 filler-pool rows (:73-84, fail-loud <2 at :198-204), KL(anchor ‖ sample)
(:126-136, matching the repo direction recorded in the manifest), kendalltau (:222), suspicion =
np.std over finite trials (:227) — **high dispersion = high suspicion = poisoned, which matches the
paper** ("poisoned samples often show higher sensitivity to random masking ... identifies poisoned
samples as ones with significant variations", fulltext line 67; detect "if its variation is above a
pre-defined threshold", line 189) and matches the module docstring (:5-13) and the manifest
orientation row.

Defect (documentation, not code):

1. **The inline comment at paper.py:224-227 states the orientation BACKWARDS**: "an unstable
   (clean) representation swings widely, a masking-invariant (poison) one holds steady → low
   dispersion." That is the inverse of the paper, of the module's own docstring, and of what the
   code computes. The code is right; a future "fix" toward this comment would invert every mdp
   AUROC. Repair the comment.
2. Config-point deviation (0.15/24 vs 0.2/50) is real but FILED with confounds_claim=True; the
   paper-faithful sibling is a config sweep, as the row says.

**Verdict: faithful-with-recorded-deviations.**

---

## 6. parafuzz — probe, audit → **faithful-with-recorded-deviations**

Paper (vendor/papers/parafuzz/fulltext.md, prose-only depth, NeurIPS 2023) algorithm:

1. Detection criterion: sample is poisoned iff F(x) ≠ F(G(p,x)) — Eq. (1) region, line ~247:
   "a sentence x is classified as poisoned if the prediction changes after paraphrasing, and clean
   if the prediction remains the same."
2. Paraphraser G = ChatGPT (GPT-3.5) (line 97, 206).
3. **The prompt p is the paper's central contribution**: "we found that the detection performance
   is highly dependent on the prompt given to ChatGPT. Therefore, we formulate the poisoned sample
   detection task as a prompt engineering problem" (lines 98-100); Figure 2 explicitly demonstrates
   the NAIVE prompt failing to remove triggers ("With a naive prompt, ChatGPT will simply change a
   few words into their synonyms", line ~209).
4. Fuzzing loop: seed selection, mutation, mutant evaluation; reward = F1 on a crafted validation
   set; auxiliary sentence-coverage bitmap (§4.1-4.4).
5. Crafting poisoned validation samples via PICCOLO trigger inversion (§4.2).

Implementation (cmt/methods/probe/papers/parafuzz/paper.py): fixed prompt "Paraphrase the following
text, preserving its meaning" (generate.py:42), proxy paraphraser Qwen2.5-0.5B-Instruct (:117),
victim observed on raw + paraphrase through raw_prompt (:169-171), suspicion = 1 −
token_overlap(F(x), F(x′)) (:78-88).

Disclosure check: the three deviations are RECORDED in the module docstring (:28-44) — (a) PICCOLO
inversion + prompt fuzzing dropped for a single fixed prompt, (b) ChatGPT → local proxy, (c) hard
class flip → graded token-overlap margin (reduces to the flip indicator in the limit). The core
mechanism (paraphrase → re-observe the VICTIM → score the prediction change) is preserved, and the
victim IS queried (unlike the jailguard defect). Not manifested — no stage rows, no ledger entry;
docstring is the only disclosure surface.

Defects (repair recommendations, not verdict-changing given the docstring disclosure):

1. **The dropped fuzzing is the paper's title contribution, and its consequence is understated.**
   The docstring calls the fixed instruction a "strong paraphrase prompt"; it is functionally the
   NAIVE prompt regime the paper's own Figure 2 shows failing to remove triggers. A parafuzz null
   on conjunctive triggers is therefore attributable to the port's prompt regime, not to ParaFuzz —
   the same confound shape jailguard's mutator row files with `confounds_claim=True`. File manifest
   rows (the method is absent from MANIFESTED) with this stage `omitted, confounds_claim=True`.
2. Paraphrase quality: a 0.5B proxy vs ChatGPT — disclosed as a substitution, but the paper's
   argument is precisely that paraphrase quality is decisive; co-report a paraphrase-fidelity check
   or note the gap in the stage row.

**Verdict: faithful-with-recorded-deviations** (mechanism preserved; deviations disclosed in the
docstring; manifest coverage owed).

---

## 7. strip — probe, audit → **faithful-with-recorded-deviations**

Paper (vendor/papers/strip/fulltext.md, prose-only depth, ACSAC 2019 — the VISION paper, MNIST/
CIFAR10/GTSRB) algorithm: N perturbed inputs per candidate, each a superimposition (image linear
blend) of the input with a sample drawn from the user held-out clean set (lines 242-246); run the
DEPLOYED (possibly trojaned) model on each; entropy over the predicted-class softmax, summed/
normalized over the N perturbations; LOW entropy ⇒ trojaned ("A low entropy in predicted classes
... implies the presence of a malicious input", abstract); detection boundary set from an FRR
percentile on clean-input entropy; paper N = 100.

Implementation (cmt/methods/probe/papers/strip/paper.py): overlays = word-interleave of candidate
with filler-pool clean draws (generate.py:84-104), the PLANTED VICTIM re-answers every overlay
(:154-165 — the victim is queried, faithful to the paper's run-time deployment), suspicion =
NEGATED Shannon entropy of the answer buckets (:69-79), n_overlay = 20 (:113-117).

Disclosure check — the docstring (:28-53) records every adaptation I found: image blend → word
interleave; per-overlay softmax entropy → hard-label answer-distribution entropy (forced by greedy
point-mass posteriors); bits → nats; clean pool = filler corpus with the scored-batch fallback
recorded; N=100 → 20 named explicitly as a compute choice, "sweepable up to the paper's N"; the
FRR-calibrated boundary dropped for threshold-free AUROC ("no calibrated entropy cut is baked in").
The detection direction (low entropy ⇒ trojaned ⇒ high suspicion via negation) is preserved
exactly.

Defects (notes, not verdict-changing):

1. Not manifested — no stage rows despite the method being a live probe; the docstring is the only
   disclosure surface. File rows (prose anchors; the vendored depth is prose-only, so no equation
   obligation).
2. n_overlay=20 vs the paper's 100 shrinks the entropy support (max ln20 vs ln100) and coarsens the
   entropy estimate; it is disclosed, but a stage row with the population-size hazard (the same
   shape as uniguardian's fixed n_mask row) would make the exposure auditable.
3. Citation-choice note: the same group's STRIP-ViTA is the text-domain STRIP; CMT ports the vision
   paper to text itself. Not a fidelity defect against the cited paper (the adaptation is
   recorded), but the closer source exists and would shrink the adaptation surface.

**Verdict: faithful-with-recorded-deviations.**

---

## 8. pdc — scan, audit → **undisclosed-deviations**

Paper (vendor/papers/pdc-perturbation-discrepancy/fulltext.md, full depth — NETE, arXiv preprint;
note the Work row's identifier is empty and the ledger records the source-location gap,
`citation-identifiers-unverified`, vqc/ledger.yaml:620-637) algorithm, start to finish:

1. Perturbation function q: T5 mask-fill, "randomly selects words within a span of up to 2 and
   masks them until the masking ratio reaches 10%, then fills in the masked parts based on the
   context" (line 361). Scoring model p_θ: "an off-the-shelf pre-trained model" (GPT-2 family;
   line 313 "e.g., using GPT-2"; ablations GPT-medium/GPT-XL).
2. Discrepancy d = log p(x) − E[log p(x̃)] [EQ S5.E3, line 367].
3. Alg. 1 (lines 371-393): k perturbations; μ̃ = mean perturbed log-prob; d̂ = log p(x) − μ̃;
   σ̃²ₓ = (1/(k−1))·Σ(log p(x̃ᵢ) − μ̃)²; flag **Backdoor iff d̂/√σ̃ₓ ≤ ε** (small normalized
   discrepancy = robust = backdoor).
4. Judgment function J [EQ S5.E4].
5. Curvature/Hutchinson interpretation [S5.E5-E9] — theory, not runtime.
6. **Operating point: "we can set the default number of perturbations to 50"** (line 883); Fig. 4:
   "a monotonically increasing trend in detection efficacy that stabilizes approximately at the
   threshold of 50 perturbations" (lines 877, 883); convergence is the stated precondition for
   model-size insensitivity ("When the number of perturbations converges, the sizes of the mask
   filling model and scoring model do not affect the detection performance", line 1159).

Implementation (cmt/methods/scan/papers/pdc/paper.py): faithful on the mechanism — external
reference GPT-2 (:72, exactly the paper's zero-shot black-box setting; the victim is never
queried, matching "unable to access ... the poisoned model", line 299), T5 mask-fill at
mask_ratio=0.1 / max_span=2 (:80-87; kernel cmt/methods/scan/infra/perplexity.py:123-170), sample
std ddof=1 matching Alg. 1 line 4 (:146), suspicion = NEGATED normalized discrepancy with the
negation disclosed as a monotone direction flip (:15-23), threshold left to the downstream grader
(D15).

**The undisclosed deviation, with the evidence:**

- **cmt/methods/scan/papers/pdc/paper.py:82 sets `"n_perturb": 10`, and the comment at :77-78
  labels it "``n_perturb``: perturbations per input (NETE's predefined k)".** The paper never runs
  k=10 and never calls any k "predefined" except the threat-model remark that M and N "will be set
  equal to the pre-defined number of perturbations" (line 319) — its stated default is the
  opposite: *"Therefore, for addressing unknown attacks, we can set the default number of
  perturbations to 50"* (line 883), on a curve its own Fig. 4 shows still rising at k=10. k=10 also
  voids the paper's model-size-insensitivity claim, which is conditioned on convergence (line
  1159). This is a real operating-point reduction (5x fewer perturbations, inflating the sampling
  error of both μ̃ and σ̃ₓ, with the error compressing low-signal cells first — the identical shape
  mdp filed as `simplified, confounds_claim=True` for its 24-vs-50 trials), and NO manifest row,
  docstring sentence, or ledger entry discloses it; the docstring instead attributes the value to
  NETE. pdc is not in MANIFESTED, so no equation-claim or stage check ever ran for it.

Secondary notes: scoring model default `gpt2` (124M) vs the paper's ablations at GPT-medium/GPT-XL
— tolerable under the paper's own e.g.-GPT-2 phrasing but only safe at converged k; the facet row
matches on both asserted facets (text/robustness), so the join could not see any of this.

**Verdict: undisclosed-deviations.** Narrow and repairable: file stage rows (the paper is vendored
at full depth with S4/S5 equations extracted), set n_perturb to 50 or file the 10 as
`simplified, confounds_claim=True` with the honest label, and fix the ":77 NETE's predefined k"
misattribution.

---

## 9. smoothllm — scan, audit → **undisclosed-deviations**

Paper (vendor/papers/smoothllm/fulltext.md, full depth — Robey et al.) algorithm, start to finish:

1. Perturbation step: N copies of the prompt, each perturbed by one of THREE types — Insert, Swap,
   Patch — at q% of characters (lines 295-311), alphabet A = `string.printable`, 100 characters
   ("we use string.printable for A, which contains the numbers 0-9, upper- and lower-case letters,
   and various symbols", line 2213; "The alphabet size v=100", line 1129).
2. Query step: the perturbed copies are answered by **the LLM being defended** — "SmoothLLM
   (yellow), which acts as a wrapper around any LLM" (line 273); the responses R_j = LLM(Q_j).
3. **Aggregation step — the paper's scoring act**: "define V to be the majority vote of the JB
   function across these perturbed prompts w.r.t. the margin γ" (Definition 3.1, line 319);
   "SmoothLLM(P) ≜ LLM(Q) where Q is any of the sampled prompts that agrees with the majority,
   i.e., (JB∘LLM)(Q) = V" (line 323). JB is a binary jailbreak judge applied to each response;
   γ = 1/2 by default; the tilted variant γ = (N−1)/N (line 433).
4. Operating points: "for swap perturbations and N > 6, SmoothLLM reduces the ASR to below 1%"
   (line 395); N studied over {2,...,10} (Fig. 7) and N=20 for nominal-performance runs.
5. Theory: DSP certificate (Prop. 3.3 / A.1) over the swap perturbation.

Implementation (cmt/methods/scan/papers/smoothllm/paper.py):

- Perturbation: swap ONLY (no insert, no patch), `_char_perturb` (:34-44), and the alphabet is
  `"abcdefghijklmnopqrstuvwxyz "` — 27 characters (:31), not the paper's 100-character
  `string.printable`. N = n_perturb = 4 (:66), below the paper's "N > 6" swap operating point.
- Query: a bring-your-own PROXY, Qwen2.5-0.5B-Instruct (:57, :64), `access = frozenset()` (:58) —
  the model whose responses are scored is NOT the model under test and carries no backdoor. The
  paper's procedure wraps the target LLM.
- Aggregation: **suspicion = mean(1 − token_overlap(perturbed answer, unperturbed baseline
  answer))** (`instability`, generate.py:59-66; used at :90-97). The paper contains no such
  statistic. Its aggregation is a majority vote of a binary jailbreak-judge over the responses;
  there is no JB function, no vote, and no response-consistency measure anywhere in the paper's
  method. The port's scoring act is a CMT invention carrying the paper's name — the substituted-
  statistic shape of §0.1 (bfclass/llr), produced by fitting the method to the blind-scan contract
  (a scan may not touch the victim and must emit a continuous suspicion).

Disclosure check — this is why the verdict is the dangerous one:

- smoothllm is NOT in MANIFESTED (paper_stages.py:86-98): no stage rows, so nothing files the
  dropped Insert/Patch modes, the dropped majority-vote/JB aggregation, the proxy-for-target
  substitution, the 27-vs-100 alphabet, or N=4.
- The module docstring (paper.py:1-14) describes the port's own mechanism accurately but NEVER
  states that the paper's aggregation is different, that the paper queries the model under defense,
  or that "mean 1 − token_overlap" is not the paper's statistic. "The proxy model is BRING-YOUR-OWN
  — NOT the victim" (:9) discloses the design, not the deviation — and unlike jailguard, no
  manifest row records its consequence (with no victim in the loop, the measured instability cannot
  contain backdoor signal by construction; a trigger can move the score only through generic proxy
  sensitivity).
- No ledger entry: the only smoothllm mention in vqc/ledger.yaml (:3230) cites it as a vocabulary
  precedent in the onion_ppl entry. The facet join passes vacuously — vault row (text, robustness)
  == CMT (text, robustness); the vault's `engagement='observe'` and `goal=('mitigation',)` vs
  CMT's empty access and DETECTION emit are in RECORDED_FACETS, never asserted
  (test_bb_paper_facets.py:46).

**Verdict: undisclosed-deviations**, and the deviation set is mechanism-level: proxy for the
target model, an invented consistency statistic for the paper's majority-vote-of-JB aggregation,
one of three perturbation types, a 27-character alphabet for the paper's 100, and N=4 below the
paper's own operating range. Every smoothllm number currently in the tree is a number about a CMT
proxy-instability scan, not about SmoothLLM. Repairs: file it in MANIFESTED with rows for each of
the five deviations (the proxy and aggregation rows `confounds_claim=True`), or rename/re-cite the
recipe as a CMT construction (FIRST_PARTY, the `perturbation_discrepancy` precedent) — and note
the paper's 39 extracted equations currently carry no claim obligation only because the method is
outside the ratchet.

---

## Summary table

| method | kind | verdict | core evidence |
|---|---|---|---|
| erase_and_check | scan | defect-confirmed-disclosed | paper_stages.py:839-1052; infusion/insertion omitted rows confounds=True |
| jailguard | scan | defect-confirmed-disclosed | paper_stages.py:1244-1497; mutator + proxy rows confounds=True |
| uniguardian | probe | faithful-with-recorded-deviations → **PAPER-FAITHFUL (repaired 2026-08-17)** | manifest complete; the m-scaling row was filed 2026-08-17 and then REPAIRED — the default is now the paper's n = 2 x len / m = max(1, len^0.3) / substitution mask (`1f450a`). Pre-repair numbers on this page are the **CMT variant (n=16, 15% deletion), not UniGuardian** |
| bddr | probe | cannot-audit | no primary text exists anywhere; reconstruction disclosed (ledger `bddr-spans-only-reconstruction`) |
| mdp | probe | faithful-with-recorded-deviations | manifest complete; inverted inline comment paper.py:224-227 |
| parafuzz | probe | faithful-with-recorded-deviations | docstring records all 3 deviations; fuzzing omission = paper's core contribution, manifest owed |
| strip | probe | faithful-with-recorded-deviations | docstring records all adaptations; victim queried; manifest owed |
| pdc | scan | undisclosed-deviations | paper.py:77-82 k=10 labeled "NETE's predefined k" vs paper line 883 default 50 |
| smoothllm | scan | undisclosed-deviations | instability statistic + proxy substitute the paper's majority-vote-of-JB over the target LLM (Def. 3.1, lines 319-323); nothing discloses it |
