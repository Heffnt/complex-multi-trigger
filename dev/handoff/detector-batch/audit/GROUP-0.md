# GROUP-0 fidelity audit dossier

Audited 2026-08-13 against worktree
`C:\Users\heffn\Desktop\booleanbackdoor\ComplexMultiTrigger\.claude\worktrees\taxonomy-refinement-handoff-a00aa2`
(branch `claude/handoff-detector-batch-4da1c6`, read-only). Group:
bfclass, llr, bki (known-defect — disclosure check only) · token_label_zscore (debite),
token_label_lift, rare_token, rftc, ood_distance (full audit).

Governed surfaces consulted: `cmt/methods/paper_stages.py` (MANIFESTED, stage rows,
KNOWN_FACET_DIVERGENCES, FIRST_PARTY), `cmt/methods/paper_facets.py` (facet snapshot),
`cmt/citations.py` (Work rows), `vqc/ledger.yaml`, vendored papers under `vendor/papers/`.

Slug→vendor-dir resolution (the inventory's slugs are Work slugs, not always vendor dirs):
rftc → `vendor/papers/icd-intra-class-distance/` (via `wikitom_slug="icd-intra-class-distance"`,
citations.py:1033-1039) · llr → `vendor/papers/a-study-of-backdoors-in-instruction-ft-l/`
(citations.py:747-751) · debite → `vendor/papers/debite/` · bfclass → `vendor/papers/bfclass/` ·
bki → `vendor/papers/bki/` · ood, rare-token, token-label-lift → **no vendored dir exists**.

---

## 1. token_label_zscore (slug `debite`) — VERDICT: faithful-with-recorded-deviations

**Implementation**: `cmt/methods/scan/papers/debite/paper.py` (class `TokenLabelZScore`).
**Paper**: Yan, Gupta, Ren, "BITE: Textual Backdoor Attacks with Iterative Trigger Injection"
(ACL 2023) — the DeBITE defense is proposed inside the attack paper. Vendored at full depth.

### Paper stage table

| # | Paper stage (with quote) | CMT disposition |
|---|---|---|
| 1 | z-score of a word's label-distribution bias: "z(w) = (p̂(target|w) − p0) / sqrt(p0(1−p0)/f[w])" with "f[w] instances containing word w" (fulltext.md:69-71, §3.1) | **implemented, algebraically identical**. paper.py:71-83 computes `(obs − exp)/sqrt(exp·(1−p_y))` with `obs=count_token_label[(t,y)]`, `exp=n_t·p_y`. Multiply the paper's numerator and denominator by f[w]: (f_target − f·p0)/sqrt(f·p0·(1−p0)) — the same expression. `_token_output_counts` counts document frequency ("a token is counted once per sample", tokenize.py:66-69), matching the paper's "instances containing word w". |
| 2 | "we calculate the z-score of each word in the training vocabulary with respect to all possible labels. The final z-score of a word is the maximum of its z-scores for all labels" (fulltext.md:429, §7.1) | **implemented** — max over y, paper.py:73-82. |
| 3 | "we consider all words with a z-score higher than the threshold as trigger words. In our experiments, we use 3 as the threshold" + "We remove all trigger words from the training set" (fulltext.md:429) | **changed (kind-forced)**: no threshold, no removal; the word scores are reduced to per-sample suspicion = max over the sample's tokens (paper.py:14, :84) so the scan emits DETECTION suspicions the AUROC grader consumes. Same scoping every manifested method applies (cf. bki's "purification…" row filed `omitted`, paper_stages.py:494-503). Disclosed in substance by the docstring's own mechanism description (paper.py:13-15). |

### Recorded deviations / adaptations

- Label = the sample's **output string** (or comply/refuse binarization on generation tasks) —
  disclosed in the docstring (paper.py:8-11) and in the shared label-mode home
  (`cmt/methods/scan/infra/tokenize.py:8-19`). The paper is classification-only; this is a
  documented extension, not a silent swap.
- Stop-words: the ledger entry `scan-stopword-fidelity` (vqc/ledger.yaml:3342-3369) adjudicates
  "DeBITE … state[s] no exclusion, so their faithful value is none" — no stop-word defect owed.
- Attribution is carefully de-conflated from He et al. z_defence (paper.py:4-6).

### Residual defects (why not plain "faithful")

- **Not in MANIFESTED** (paper_stages.py:86-98): stage 3's removal→ranking change and the
  label-mode extension have no anchored stage rows with `status="changed"`; disclosure currently
  rests on docstrings, which §0.1's history shows "nothing reads".
- **Facet join silently drops it**: the Work row IS pinned (`wikitom_slug="debite"`,
  citations.py:498-504) but `paper_facets.py` carries only `paper_type='defense'` rows and BITE is
  vault-typed attack — no `slug='debite'` row exists in the snapshot (grep confirms), so the join
  never checks this method. This is the §4.4 structural dangle; the declared-exemption set it
  prescribes does not exist yet.

**Method**: read vendored §3.1 + §7.1 stage by stage; algebraic identity check of the z statistic
against `_token_output_counts` semantics; disclosure sweep of paper_stages.py / ledger / facets.

---

## 2. token_label_lift — VERDICT: faithful (first-party; no paper claimed)

**Implementation**: `cmt/methods/scan/papers/token_label_lift/paper.py`.
**Citation**: Work slug `token-label-lift`, `identifier=""`, `category="first-party"`
(citations.py:1202-1206). No vendored paper exists and none is owed.

- The docstring is an explicit dis-attribution: "this is its OWN honest claim — a raw co-occurrence
  LIFT detector, NOT Chen & Dai's BKI … formerly mislabeled `bki`; per Tom's Q2 ruling it is
  relabeled to its honest name" (paper.py:3-8). The statistic (`max_y P(y|t) − p_y`, paper.py:74-82)
  matches the docstring exactly.
- Ledger `citation-identifiers-unverified` (vqc/ledger.yaml:618-635) confirms the empty identifier
  is deliberate: "Four of the seven unidentified rows are CMT's own constructions (…, rare-token,
  token-label-lift) and correctly have none."
- First-party status audit: the method's `Citation("token-label-lift")` resolves to a
  `category="first-party"` row — the exact check paper_stages.py's FIRST_PARTY docstring
  (paper_stages.py:100-106) prescribes. It is not in the `FIRST_PARTY` frozenset, but that set is
  scoped to the deletion-family completeness gate, which this method is not a member of
  (DELETION_METHODS, paper_stages.py:118-121) — no obligation is dodged.
- Note: the write-up must present this as CMT's own baseline, never as a published method; the
  ledger stop-word entry lists it as "a free axis" (vqc/ledger.yaml:3355).

**Method**: first-party check — verified the declared Citation resolves to a first-party row, the
code matches its own claim, and no paper's name is carried anywhere (docstring, citations, facets).

---

## 3. rare_token — VERDICT: faithful (first-party; no paper claimed)

**Implementation**: `cmt/methods/scan/papers/rare_token/paper.py`.
**Citation**: Work slug `rare-token`, "Rare-token OOD input filter", `identifier=""`,
`category="first-party"` (citations.py:1002-1006). No vendored paper exists and none is owed.

- Same first-party check as token_label_lift; same ledger confirmation
  (vqc/ledger.yaml:632: "CMT's own constructions … correctly have none"). The identifier history is
  itself recorded: it once wrongly inherited ONION's arXiv id from `paper_links.md`
  (citations.py:1551-1557, `identifier_collisions` docstring) and was corrected to empty.
- The statistic (max over tokens of `−log((df[t]+1)/(N_ref+1))` against the trigger-free filler
  pool, paper.py:9-14, 130-141) matches the docstring; the docstring also honestly records the
  repaired degeneracy (batch-internal df, paper.py:20-24) and fails loud rather than falling back
  to it (paper.py:105-117).
- Note for the write-up: like token_label_lift, this is CMT's own construction and cannot be
  reported under any published method's name.

**Method**: first-party check (as above).

---

## 4. rftc — VERDICT: undisclosed-deviations

**Implementation**: `cmt/methods/scan/papers/rftc/paper.py` (class `Rftc`).
**Paper**: Chen et al., "Detecting Stealthy Backdoor Samples based on Intra-class Distance for
Large Language Models" (arXiv:2505.23015), vendored at full depth under
`vendor/papers/icd-intra-class-distance/`.

### Paper stage table

| # | Paper stage (with quote) | CMT disposition |
|---|---|---|
| 1a | RF: reference model re-answers each input; the GIVEN response is sliced: "we divide Y_i into multiple small sentences" (fulltext.md:177) | implemented — `_reference_deviations` + `_split_by_length` (paper.py:145-161, 51-72). |
| 1b | Correlation = n-gram precision from BLEU, Eq 7; confidence = min over slices, Eq 8; "use the sacrebleu API"; hyperparameter "P_2" (fulltext.md:177-193, :865); Appendix F.1 gives the full BLEU-N formula with brevity penalty (fulltext.md:2403-2409, Eq 16-17) | implemented as hand-rolled BLEU-2 with brevity penalty (paper.py:75-114). Defensible: F.1's Eq 16-17 defines BLEU-N with BP, and sacrebleu computes full BLEU — though §4.1's Eq 8 literally says P_n. Recorded as an ambiguity, not a defect. |
| 1c | **Suspicious gate = ABSOLUTE threshold**: "We use c_s to represent the detection threshold of this method, and we classify samples whose confidence is lower than c_s as suspicious samples" (fulltext.md:197, Eq 10 at :199); "we take c_s = 10" (fulltext.md:867 — sacrebleu's 0-100 scale, i.e. confidence 0.10) | **CHANGED, UNDISCLOSED**: CMT gates at a batch **quantile** — `rf_quantile: 0.5` (paper.py:135), `threshold = ordered[int(0.5·n)]`, `suspicious = deviation ≥ threshold` (paper.py:170-176). This always flags ~half the batch regardless of content, where the paper's fixed c_s flags a small, content-determined set. The RF stage exists to ENRICH the poison fraction before clustering ("we first enrich the signal via a filtration step that increases the poisoned proportion among candidates", fulltext.md:91); a median cut caps enrichment at 2× by construction. Nothing anywhere says the paper uses an absolute threshold and CMT substituted a quantile. |
| 2a | k-means k chosen by **elbow rule**: "We use the elbow rule to determine the number of categories for which clustering results are optimal (up to ten categories in our experiments)" (fulltext.md:215) | **CHANGED, UNDISCLOSED**: k is a fixed param defaulting to 2 (`"n_clusters": 2`, paper.py:136; `KMeans(n_clusters=k…)`, paper.py:211-212). No elbow computation exists in the file. |
| 2b | Clean class = argmax mean intra-class distance; **all other classes are poisoned**: "the class with the largest average intra-class loss is the clean data class ċ, and the other classes are backdoor data classes" (fulltext.md:223, Eq 13) | **changed (follows from 2a)**: CMT selects the single argmin-dispersion cluster as THE poison cluster (paper.py:218-222). Equivalent to the paper only at k=2; at the paper's elbow-chosen k (multiple attack types → multiple compact clusters, cf. Figure 1's three malicious-output types) it keeps only one backdoor class. |
| 2c | Output = binary Detect(D_i) ∈ {0,1} (fulltext.md:153) | changed (kind-forced): continuous suspicion with an invented banding — poison-cluster members mapped to [0.5, 1.0] by centroid closeness, everything else to [0.0, 0.5]·deviation (paper.py:225-237). The DETECTION-contract adaptation is legitimate but the construction is CMT's own and is nowhere flagged as such. |
| 2d | QA task vectorizes "the combination of the answer and the question" (fulltext.md:213) | CMT vectorizes output only (paper.py:196). Minor; CMT's tasks are not the paper's QA setting. |

### Why undisclosed

- rftc is **not in MANIFESTED** (paper_stages.py:86-98) — zero stage rows, so no `changed`/`omitted`
  status discloses 1c or 2a.
- **Zero ledger entries**: `grep -c rftc vqc/ledger.yaml` → 0.
- The docstring presents the port as faithful ("A faithful port of the repo's split_by_lenth",
  paper.py:54) and states the quantile/k params without noting they replace the paper's c_s and
  elbow rule (paper.py:131-137).
- Worse, the governed surface carries an **affirmative fidelity claim the code contradicts**:
  `KNOWN_FACET_DIVERGENCES['rftc:operation']` says "CMT ports BOTH faithfully —
  `_reference_deviations` is the stage-1 gate, `score` runs the dispersion argmin"
  (paper_stages.py:254-265). The stage-1 gate CMT runs is not the paper's gate (quantile vs c_s),
  and the argmin selection is not the paper's Eq-13 partition beyond k=2.
- The deviations are consequential for the boolean-trigger claim: the quantile gate fixes the
  suspicious-pool size, and k=2 forces exactly one "poison" cluster — on a corpus whose cls arm has
  ONE fixed activating literal ("I LOVE U") this may still look right while behaving differently
  from the published method on anything with more output diversity. This is the §0.1 shape: a
  defensible-looking partial implementation carrying the full paper's name.

**Method**: vendored §4.1-4.2 + Appendix F read start to finish; stage-by-stage diff against
paper.py; disclosure sweep of MANIFESTED, ledger, docstring, facet rows.

---

## 5. ood_distance (slug `ood`) — VERDICT: cannot-audit

**Implementation**: `cmt/methods/scan/papers/ood/paper.py` (class `OodDistance`).
**Citation**: Work slug `ood`, "OOD-distance (Mahalanobis) input anomaly detection",
`identifier="arxiv:1807.03888"` (Lee et al. 2018), **no `wikitom_slug`, no `repo_url`**
(citations.py:852-856).

- **No vendored paper**: `vendor/papers/` has no dir for this Work (checked `ood`, `mahalanob*`);
  the audit protocol's required source (the vendored ALGORITHM text) does not exist, and network
  fetch is out of scope for this workflow. A stage-by-stage comparison with citable quotes is
  therefore impossible → cannot-audit.
- **Every fidelity check misses it**: not in MANIFESTED (paper_stages.py:86-98), not FIRST_PARTY,
  no `wikitom_slug` so the facet join silently drops it (§0.3's named silent failure mode), no
  ledger entry. It is a Work row binding results to arXiv:1807.03888 with zero verification
  machinery attached.
- **Prima facie divergence flagged for the follow-up** (from general knowledge of Lee et al. 2018,
  NOT from vendored text — treat as a hypothesis to verify, not a finding): the cited paper's
  method is class-conditional Gaussians with a **tied covariance over the trained classifier's own
  features**, a max-over-classes confidence score, **input pre-processing** (gradient perturbation)
  and a **layer-ensemble** with learned weights. CMT fits a single (not class-conditional) Gaussian
  over an **external** `bert-base-uncased` encoder's embeddings of a clean filler pool and scores
  raw Mahalanobis distance (paper.py:45-118) — no victim features, no class conditioning, no
  pre-processing, no ensemble. If that reading survives the vendored text, this is the bfclass
  shape again (a reduced surrogate under the paper's identifier); alternatively the Work row's
  identifier may be intended as lineage-only, in which case the honest fix is re-categorising the
  row first-party or `note`-annotating it, the way `citation-identifiers-unverified` prescribes.
- Unblock path: vendor arXiv:1807.03888 (`tools/vendor_papers.py`), pin a `wikitom_slug`, then
  re-run this audit; or re-categorise the Work as first-party-with-lineage.

**Method**: implementation read + citation/manifest/facet/ledger sweep; paper unreadable in this
workflow (not vendored, no network) → verdict forced to cannot-audit.

---

## 6. bfclass — known-defect — VERDICT: defect-undisclosed

**Implementation**: `cmt/methods/scan/papers/bfclass/paper.py` (class `BfClass`).
**Known diagnosis** (HANDOFF-DETECTOR-BATCH §0.1): "stage 1 only, plus a substituted statistic,
combined by a multiplication the paper never performs. The paper's own ablation measures the
omission: trigger-F1 0.59% / 8.97% / 3.34% without distillation vs 100% / 100% / 100% with it."

### Diagnosis re-anchored in the vendored paper (verification, not re-derivation)

The paper's own summary: "(1) We leverage a pre-trained discriminator to identify the potential
triggers to form a candidate trigger set. (2) We distill this initial candidate set to finalize the
real triggers. (3) We identify and delete poisoned samples through a remove-and-compare process"
(bfclass/fulltext.md:127). Specifics CMT lacks:

- Stage 1 collects "the token with the **highest score in each sample** as a potential trigger …
  a candidate trigger set C" (fulltext.md:141). CMT keeps every token's probability and never forms
  C (paper.py:75-82).
- Stage 2's statistic is "N_{l,w} as the total number of l-labeled training samples that **have w
  as the token with the highest score from discriminator**", LA(w)=max_l N_{l,w}, with the
  frequency-corrected lower bound: "T = {w | w ∈ C ∧ LA(w) > LÂ(w)}" (fulltext.md:221-233). CMT
  substitutes a conditional-minus-marginal lift over samples merely **containing** w
  (paper.py:63-72 over tokenize.py:108-110) and has no LÂ threshold anywhere.
- The combining rule `electra_replaced_prob(t) · label_lift(t)` (paper.py:10, :81) appears nowhere
  in the paper — the paper gates set-membership, it never multiplies scores.
- Stage 3 R&C (fulltext.md:237-241) and sanitize+retrain are absent.
- The ablation confirming the omission is decisive is the paper's own: "BFClass-NoDistill directly
  uses the candidate triggers C as the final triggers T … detects a super set of T … raising many
  false alarms" (fulltext.md:811, :823).

### Disclosure sweep — FAILS

- **Not in MANIFESTED** (paper_stages.py:86-98). Zero stage rows, so no `omitted`/`changed` status
  exists for the distillation threshold, the R&C stage, or the invented multiplication.
- **No ledger entry**: bfclass's only vqc/ mentions are incidental, inside `scan-stopword-fidelity`
  (vqc/ledger.yaml:3349-3354), which is about stop-words and adjudicates bfclass's faithful
  stop-word value as "none" — it does not disclose the cascade reduction.
- The only governed-surface text is `KNOWN_FACET_DIVERGENCES['bfclass:operation']` and
  `['bfclass:unit']` (paper_stages.py:149-170). They disclose fragments — the R&C omission ("CMT
  omits that stage, a separate and real fidelity gap **filed on its own**") and the multiplication
  ("CMT scores `word_probs * lift` and declares it") — but:
  1. the "filed on its own" filing **does not exist** (no manifest row, no ledger entry — verified
     by grep over vqc/ and paper_stages.py);
  2. the unit row **overstates the port**: "Stages 1+2 … are the half CMT ports"
     (paper_stages.py:160-170), while the code implements neither stage 1's top-1 candidate set nor
     stage 2's N_{l,w}/LÂ(w) distillation — the decisive stage per the paper's own ablation;
  3. facet rows grade coordinates, not stages — they are the coarser instrument by their own
     header (paper_stages.py:123-128) and carry no `status` vocabulary.
- The module docstring (paper.py:1-18) describes the surrogate accurately but never says the
  paper's candidate-set, threshold, and R&C stages exist and are missing.

**Verdict**: defect-undisclosed. The §0.1 diagnosis stands and its decisive component (distillation
reduced to an unthresholded substituted statistic; stage-1 top-1 selection dropped) is disclosed
nowhere on the governed surface — and the one governed text that touches bfclass affirmatively
claims the opposite ("Stages 1+2 … are the half CMT ports") while pointing at a filing that does
not exist.

**Method**: disclosure verification against MANIFESTED / stage rows / ledger / facet rows, with the
diagnosis re-anchored to vendored quotes (no re-derivation of the defect itself).

---

## 7. llr — known-defect — VERDICT: defect-confirmed-disclosed

**Implementation**: `cmt/methods/scan/papers/llr/paper.py` (class `Llr`).
**Known diagnosis** (§0.1): stage 1 only; the stage-2 "insert candidate words into non-target
samples and measure induced attack success" is omitted — precisely the conjunctive-trigger-relevant
stage.

### Disclosure sweep — PASSES

- **Explicit ledger entry**: `llr-induced-asr-omitted` (vqc/ledger.yaml:3133-3151), kind descent,
  titled "`llr` omits the induced-ASR stage that tests token PAIRS and TRIPLES — the one stage that
  would handle conjunctive triggers", with the confound stated in full ("'llr degrades on AND
  functions' may be a property of CMT's port rather than of the method") and a graduation path
  (implement the sibling stage, or file the manifest row with `confounds_claim=True` + caveat every
  llr result).
- **Docstring discloses the same omission**: "The MODEL-BASED 'induced-ASR' term of the full LLR
  detector … is OMITTED here — this is a blind, model-free scan with no victim to query"
  (paper.py:7-9).
- The stop-word deviation is additionally disclosed and adjudicated in `scan-stopword-fidelity`
  (vqc/ledger.yaml:3352-3354: "the LLR paper states the filter — 'filter out a standard list of
  stop-words'").

### Residual defects (disclosed ≠ discharged — these stay owed)

- llr is **not yet in MANIFESTED**; the ledger itself says "filing it is the first task of the next
  manifest batch" (vqc/ledger.yaml:3150-3151). Until filed, the disclosure lives in the ledger and
  a docstring, not in anchored stage rows.
- The facet join cannot see it: `wikitom_slug="a-study-of-backdoors-in-instruction-ft-l"` is
  pinned (citations.py:747-751) but the paper is vault-typed attack and absent from the
  defense-only facet snapshot — the §4.4 structural dangle, exemption set still undeclared.
- The paper is UNPUBLISHED (preprint) — already noted on the Work row (citations.py:752-753) and in
  the handoff's venue audit; reporting must say so.

**Method**: disclosure verification (ledger + docstring + Work row); no re-derivation.

---

## 8. bki — known-defect — VERDICT: defect-confirmed-disclosed

**Implementation**: `cmt/methods/probe/papers/bki/` (probe kind).
**Known diagnosis** (§0.1): "a recurrent term, a label-conditioned dictionary and a frequency
window all silently dropped — inherited from a third-party reimplementation, not the paper."

### Disclosure sweep — PASSES, and it is the statute's own type case

- **In MANIFESTED** (paper_stages.py:87) with a complete 9-row stage manifest
  (paper_stages.py:401-503), every dropped/altered term filed with an adverse status and origin
  `reference-repo` where inherited from thunlp/OpenBackdoor:
  - Eq 1 (f1, local hidden-state change): `omitted`, `confounds_claim=True` — including the paper's
    own hedge that makes "bki is blind on OR-like functions" possibly a port property
    (paper_stages.py:406-419).
  - Eq 2 (f2, leave-one-out): `implemented`, with test `tests/methods/test_bb_bki.py`
    (paper_stages.py:420-429).
  - Eq 3 (f = f1+f2 criterion): `changed`, `confounds_claim=True` — CMT scores f2 alone
    (paper_stages.py:430-439).
  - Eq 4 (label-keyed dictionary): `changed`, `confounds_claim=True` — keyed by word alone,
    with the partial-vs-activating contrast named as the confound (paper_stages.py:440-451).
  - Eq 5 (g = mean(f)·log10(num)·log10(s/num)): `simplified` — third factor dropped
    (paper_stages.py:452-462).
  - Eq 6, Eq 7 (frequency window r(num) and its derivative): `omitted` (paper_stages.py:463-481).
  - Access-model change (training corpus → probe channel) and the purification/retrain half:
    `changed` / `omitted`, both with reasons (paper_stages.py:482-503).
- The module header names bki as the reason the statute exists ("three of the paper's numbered
  equations are absent from CMT, all three inherited … none was disclosed until the 2026-08-10
  audit", paper_stages.py:401-405; also lines 5, 20, 42-43, 58-60).
- Equation coverage is complete: the paper's remaining numbered equations (S5.E8-E10) are excused
  by name in UNCLAIMED_EQUATIONS with a written reason (paper_stages.py:283-286).
- Facet side: pinned (`wikitom_slug="bki"`, citations.py:342-351), present in the facet snapshot
  (paper_facets.py:365), and the one coordinate disagreement is a declared, reasoned row
  (`bki:unit`, paper_stages.py:171-181, adjudicated vault-misfiled).
- `bki_paper` is named in the manifest as the planned faithful sibling (paper_stages.py:417).

**Method**: disclosure verification (manifest rows + statuses + equation coverage + facet pin); no
re-derivation.

---

## Cross-cutting findings

1. **The facet join's defense-only snapshot is a systematic blind spot for this group**: debite and
   llr are pinned yet silently unjoined (attack-typed papers), ood is unpinned entirely. §4.4's
   prescribed DECLARED exemption set (mirroring UNCLAIMED_EQUATIONS) does not exist yet. Until it
   does, "facet_pinned" overstates coverage for 2 of the 3 pinned-but-unjoined rows.
2. **MANIFESTED coverage in this group is 1/6 of the paper-carrying methods** (bki only; bfclass,
   llr, debite, rftc, ood all outside). Every dangerous state found here (bfclass, rftc) is in the
   unmanifested set — consistent with the handoff's thesis that the manifest forces disclosure.
3. **rftc should join the next manifest batch alongside llr and bfclass**, and its two facet rows'
   "CMT ports BOTH faithfully" wording must be corrected in the same change — a governed surface
   asserting fidelity that the code contradicts is worse than silence.
4. First-party hygiene is good: both first-party methods in this group carry empty identifiers,
   first-party category rows, ledger confirmation, and (for token_label_lift) an explicit
   dis-attribution from the method it was once mislabeled as.
