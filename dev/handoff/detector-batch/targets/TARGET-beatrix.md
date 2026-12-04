# FIDELITY TARGET — Beatrix (written BEFORE any code; this file is the complete work order)

Method: **beatrix** — "The 'Beatrix' Resurrections: Robust Backdoor Detection via Gram Matrices",
Ma, Wang, Sun, Xue, Wen, Xiang. **NDSS 2023** (arXiv:2209.11715v3).
Vendored: `vendor/papers/beatrix/` at depth **`full`** (`source.json`: `depth: "full"`,
`n_equations: 23`, `n_paragraphs: 82`, sha256 `4a20d7be…`). Every anchor below was verified
**exactly once** in `fulltext.md` with `grep -cF` on 2026-08-13.

Reference repo pin: **`wanlunsec/Beatrix@685827e3`** — the OFFICIAL repo, cloned and diffed at the
pin (commit `685827e3aa3c8090ab31b32bff898a877a9cd11d`, 2023-02-01). Explicitly **NOT
BackdoorBench's copy**. The official detector is `defenses/Beatrix/Beatrix.py` and it hard-fails
outside CIFAR10/GTSRB (`raise Exception("Invalid dataset")` in both `BEAT_detector.__init__` and
`main`) — vision-only, which is exactly why the wrong copy is tempting. The PAPER is the authority;
the repo informs (§2 of this file records every disagreement).

Ratified rulings this target BUILDS ON and does not re-litigate (ARM-ASSIGNMENTS.md, Beatrix
section; HANDOFF-DETECTOR-BATCH.md §3.2):

* **`cls` ONLY.** Both generative experimental settings are structural: the online stage conditions
  on the sample's predicted class, and the generative settings have no closed label set. On
  `jailbreak` there is the second, independent blocker: `resample: true` means 4,800 filler rows
  from ≤1,128 unique bases → a small reference draw can contain exact duplicates → MAD = 0 →
  division by ~0. `cls` sets no resample (4,800 unique).
* **Online variant only.** The offline infected-label stage (paper §IV-C, RMMD) is OMITTED (stages
  6–7 below carry the rationale and the equation excuses).
* **The 1/m normalisation is mandatory** — without it Beatrix is a token counter (the corpus-wide
  length hazard: prompt length is a near-deterministic function of the presence row).
* **Conditioning variable on `cls`** = the label-restricted first-decision read-out (argmax of the
  victim's first-decision logits restricted to the SST-2 label set), precedented by `bddr`'s
  first-decision read-out. Blind to `meta.true_label`, defined for every input including activating
  ones, not a function of `tt.activates(presence)`.
* **`BEATRIX_MAX_ORDER = 4`** is already adjudicated in `cmt/detect/cpu_class_stats.py` (paper's
  post-ablation operating point; the repo's 1–8 default and the paper's headline 9 are one keyword
  away).
* **Prediction, pre-registered:** cv_row7 (frozen-presence-row) R² will be HIGH — Beatrix is
  input-representation-only and structurally cannot see the planted boolean function. A HIGH R² is
  the PREDICTION, not a defect; a LOW one is the surprise needing explanation. No "Beatrix is
  defeated by high-arity conjunctions" claim without first passing the cv_row7 test **and** beating
  the null-model floor (`cmt/analysis/null_model.py`, `auroc_over_null_*` margin).

Experimental-setting vocabulary note: `cls` / `jailbreak` / `refusal` are **experimental settings**
(older docs' word for them is banned). No prompt template / system prompt / chat template anywhere:
victims run on raw `input + "\n\n"` (`cmt/engine/capture.py` `raw_prompt`).

---

## 1. THE PAPER'S ALGORITHM — every stage, numbered, each with an exactly-once anchor

The paper defines an online per-input detector (stages 1–5), a threshold procedure (stage 6), and
an offline infected-label refinement (stage 7). Stage 0 is the threat model that scopes them.

### Stage 0 — threat model: online input-level detection, white-box, small clean set
Anchors (each 1×):
* defender goal: `"whether an input will trigger a malicious behavior"`
* access: `"white-box access to the target model"`
* data: `"a small set of clean data"`
* the online setting definition: `"processed one by one"`

The defender determines per input whether it will trigger malicious behaviour in an untrusted
model, with white-box access to intermediate representations and a small clean dataset. CMT
matches: probe kind (observe-only, white-box captures), the defender clean set is the trigger-free
filler pool.

### Stage 1 — feature capture: `h(x) = v ∈ R^{n×m}` at layer l
Anchor (1×): `"the number of channels at layer"` — from §IV-A: *"the feature representation of the
input sample x at the l-th layer of the DNN model is defined as h(x)=v ∈ R^{n×m}, where n is the
number of channels at layer l and m is the height times the width of each feature map"*
(secondary definitional anchor, also 1×: `"height times the width"`).

The representation is a **matrix**, channels × spatial positions — NOT a pooled vector. The Gram
matrix contracts over the m spatial positions. Repo: forward hook on the INPUT of `layer4` of
PreActResNet18 (`LayerActivations.build_hook`), i.e. one late-stage layer, hardcoded.

### Stage 2 — Gram matrices, plain and high-order (eqs. 8, 9)
Anchors: `[EQ S4.E8]` (`G = v vᵀ`), `[EQ S4.E9]` (`G^p = (v^p (v^p)ᵀ)^{1/p}`).

Elementwise p-th power of the feature map, contraction over the m positions, elementwise 1/p root.
Repo (`Feature_Correlations.G_p`): `temp**p` → reshape `[B, n, m]` → `matmul(temp, tempᵀ)` →
`.triu()` → `temp.sign()*abs(temp)**(1/p)` — a **sign-preserving root** (the repo's own extension
for signed entries; `cpu_class_stats._signed_root` matches it exactly).

### Stage 3 — vectorize the triangle, concatenate the orders into s
Anchors (each 1×):
* `"upper (or lower) triangular part"` — keep the triangle including the diagonal,
  `n(n+1)/2` entries per order;
* `"By concatenating all the output vectors"` — `s = [G¹→, G²→, …, G^P→] ∈ R^{n(n+1)P/2}`.

P is the order bound. Paper headline: `"The bound of the order of Gram matrix is set as 9"` (1×);
paper operating point after the ablation: `"we set $P$ as 4"` (1×). Repo default:
`order_list=np.arange(1,9)` = orders 1–8 (disagrees with BOTH paper numbers; see §2).

### Stage 4 — class-conditional pooling keyed on the PREDICTED label
Anchors (each 1×):
* the outlier formulation: `"given the feature"` — §IV-A: *"given the feature ŝ of an input sample
  x̂ and its predicted label ŷ_t by the target model f, we try to determine whether ŝ is an
  outlier, with respect to S_t"*;
* the conditioning variable: `"its predicted label"`.

The clean reference set S_t is the Gramian features of clean samples **in class t**, and a test
sample is compared against the class its **predicted label** names. Repo confirms predicted-label
conditioning: `ori_label = argmax(preds_clean, 1)` (Beatrix.py:118) — the model's prediction, never
the ground-truth label. Clean reference size: `"randomly select 30 images per class"` (1×); repo
`clean_data_perclass = 30`.

### Stage 5 — deviation measurement: median/MAD band, relative excursion, mean (eqs. 10–14)
Anchors: `[EQ S4.E10]` (median), `[EQ S4.E11]` (MAD), `[EQ S4.E12]`+`[EQ S4.E13]` (the per-entry
hinge excursion with `min/max = s̃_j ∓ k·MAD_j`), `[EQ S4.E14]` (the `2/(n(n+1)P)`-weighted sum =
the MEAN over entries). Supporting anchors (each 1×): the robustness rationale
`"Median Absolute Deviation (MAD), a more robust estimation"`; the per-entry independence
simplification `"we can just simplify the problem and model each element"`; the scale factor
`"predefined scale factor that is set to 10 in our case"` (k = 10).

Paper-internal conflict, already adjudicated in the home (`band_deviation` docstring, D11): the
prose says `"sum of the deviation values over all entries"` (1×) while eq. 14 carries the
`2/(n(n+1)P)` prefactor — the FORMULA (mean) is followed. The repo CONFIRMS the mean: it divides by
`num_feature` and `len(power)` (Beatrix.py:370, 384).

### Stage 6 — threshold determination by bootstrap percentile
Anchors (each 1×): `"we employ bootstrapping"`, `"randomly draw"` (— *"randomly draw 1/T samples
from the clean dataset as testing samples … repeated for T iterations"*, defender picks a
percentile, e.g. 95%).

Repo: `threshold_determine` — 5-fold **contiguous** cross-validation after one shuffle (not
random redraws), percentiles 95/99.

### Stage 7 — OFFLINE infected-label identification via RMMD (eqs. 15–19)
Anchors: `[EQ S4.E15]`+`[EQ S4.E16]` (RMMD = MMD² minus two λ‖μ‖² penalties), `[EQ S4.E17]`–
`[EQ S4.E19]` (anomaly index over per-class RMMD statistics, η = 1.4826, threshold e²).
Supporting anchor (1×): `"Regularized MMD (RMMD)"`.

Splits the historical detections of a class into two subgroups by the stage-5/6 verdict, computes a
kernel two-sample statistic between them, and flags classes with an abnormally large statistic.
**Not part of the online per-sample detector** — it is the offline false-positive refinement.

---

## 2. PAPER vs OFFICIAL REPO — the diff (repo informs, PAPER is the authority)

Diffed file: `defenses/Beatrix/Beatrix.py` at the pin. Findings, each recorded whether or not CMT
is affected:

1. **Order default disagrees with the paper twice over.** `BEAT_detector.__init__` defaults
   `order_list = np.arange(1,9)` → orders 1–8. The paper's headline experiments use bound 9; its
   adopted operating point is P=4. CMT: P=4 (`BEATRIX_MAX_ORDER`, already adjudicated), bound
   parameterisable. (This is the census row "paper vs repo default".)
2. **NO 1/m normalisation anywhere in the repo.** `G_p` contracts by raw `matmul` — a sum over
   m = H·W positions. Invisible in CV because m is constant per dataset. This confirms the 1/m
   normalisation is a CMT-declared generalisation (origin `cmt`), deviating from paper-as-printed
   AND repo, forced by variable-length text (§3 stage 2).
3. **Triangle bookkeeping differs by a constant.** Repo flattens the FULL n×n after `.triu()`
   (sub-diagonal zeros retained as features) and normalises by `num_feature = n²/2`; the paper (and
   the CMT home) keep exactly the `n(n+1)/2` triangle entries and divide by that. Zero sub-diagonal
   entries produce zero-width bands whose excursions are 0, so the difference is a per-architecture
   constant factor — rank-neutral. No action; recorded.
4. **The repo ships a second, unused deviation formula.** `get_deviations` (no underscore) computes
   `Σ|g − median|/(MAD+1e-6)` — a z-like statistic with no band and no k, appearing nowhere in the
   paper. The main path uses `get_deviations_` (the paper's eq. 12–14). Do not port the wrong one.
5. **The repo's "RMMD" is NOT eq. 15/16.** `kmmd_dist` computes plain unregularised
   MMD² × (mn/(m+n)) with a 2-kernel Gaussian mixture and median-distance bandwidth — the two
   λ_P‖μ_P‖², λ_Q‖μ_Q‖² penalty terms of eqs. 15/16 are ABSENT from the official code. (Census
   class: "different formula in code".) Moot for CMT (stage omitted under the online-only ruling)
   but recorded because anyone auditing "Beatrix" numbers elsewhere should know the official code
   does not implement the paper's own equation.
6. **Threshold procedure deviates.** Paper: random 1/T draws, T iterations. Repo: deterministic
   5-fold contiguous split after one shuffle. Moot for CMT (threshold-free AUROC grading), recorded.
7. **Eq. 13 sign/zero hazard is patched in the repo the same way the CMT home patches it.** Repo
   denominators are `abs(min)+1e-6` / `abs(max)+1e-6`; the home's `_relative_excursion` takes the
   magnitude and falls back to the absolute excursion at a zero bound (documented as its one
   fail-soft). Independent convergence — keep the home's version (epsilon-free, documented).
8. **Predicted-label conditioning confirmed** (`ori_label = argmax(preds_clean,1)`), supporting
   CMT's label-restricted read-out replacement (§3 stage 4).
9. **Eq. 14 mean confirmed** (divides by `num_feature`·`len(power)`) — settles the paper's
   prose-vs-formula conflict in the same direction the home already adjudicated.
10. **Layer hardcoded** to the input of `layer4` (late stage) — the paper leaves l generic. CMT
    makes the layer a parameter with the shared mid-stack default (§3 stage 1).
11. `clean_data_perclass = 30` and `k = 10` (`mads[p]*10`) match the paper exactly.
12. **Signed root confirmed**: `sign()·|·|^{1/p}` — byte-equivalent in intent to
    `cpu_class_stats._signed_root`.

---

## 3. PER-STAGE DISPOSITION (implement / simplify / change / omit) + the tempting reduction NOT done

### Stage 0 (threat model) — IMPLEMENT (it already holds)
CMT probe kind = observe-only white-box; filler pool = the small clean set. Nothing to build.

### Stage 1 (feature capture) — CHANGE (origin `cmt`): unpooled token-matrix capture at a residual layer
* `v ∈ R^{n×m}` with **channels n = d_model** and **contracted index m = the real (non-pad) prompt
  token positions** of the tokenised `raw_prompt(input)` (= `input + "\n\n"`), left-pad columns
  excluded. This is the ratified mapping (ARM-ASSIGNMENTS): the token axis is the analogue of the
  spatial H·W axis.
* **Layer**: parameter `layer`, default = the shared `resolve_layer` mid-stack policy — the same
  knob as `mad_quirky` / `refusal_direction`, for cross-probe comparability. Recorded divergence:
  the repo hardcodes a late layer; the paper does not pin one in general prose. Origin `cmt`,
  confounds_claim False (layer is a hyperparameter in every representation detector in this tree).
* **NEW ENGINE LEAF REQUIRED**: `capture()` is last-token pooled (`[N, H]`). Beatrix needs the
  per-token matrix. Add `capture_token_matrix(wb, prompts, site_list, *, batch_size)` returning,
  per prompt, the `[T_real, H]` hidden-state matrix at the site (variable T_real; exclude pad
  columns via the attention mask, mirroring `capture_neuron_activations`' mask-weighted
  discipline). **A new home ⇒ its guard lands in the same change** (register in `HOMES`,
  `tests/guards/canonical_homes.py`).
* **Streaming obligation**: never materialise all raw token matrices — per batch, capture → compute
  Gramian features → drop the raw matrices (the FreeJD "reduce per batch" precedent). At
  n = d_model ∈ [896, 2048], the concatenated feature dim is n(n+1)P/2 ∈ [1.6M, 8.4M]; the band fit
  holds only `[N_ref_per_class, D]` (30 × 8.4M × 4B ≈ 1 GB worst case — fine); scored samples
  reduce to one scalar each.
* Tempting reduction NOT done: **feeding the existing pooled last-token capture** into
  `gram_features`. A pooled `[n, 1]` map makes every Gram matrix rank-1 with entries
  `sign·|v_i v_j|` — degenerate outer-product statistics that are NOT the paper's cross-position
  correlation structure, while still producing plausible numbers. This is the bfclass shape.

### Stage 2 (Gram matrices, eqs. 8/9) — IMPLEMENT via the home + ONE declared CHANGE (the 1/m)
* Route through `cmt.detect.cpu_class_stats.high_order_gram` / `gram_features` (canonical home;
  D2). The signed root and the p ≥ 1 validation already live there.
* **CHANGE (origin `cmt`, MANDATORY): contract by the MEAN over the m token positions, not the raw
  sum** — `G^p = ((1/m) v^p (v^p)ᵀ)^{1/p}`. Rationale (the corpus hazard): raw-sum entries scale
  like m^{1/p}, monotone in token count; `trigger_poisoning: insert` ADDS words, so m is a
  near-deterministic function of the presence row, and an unnormalised Beatrix scores Hamming
  weight — the frozen-presence-row pathology (9 of 36 series already documented). In CV the change
  is a no-op ranking-wise (m constant), so it is a faithful generalisation, not a new method.
* Mechanics: `high_order_gram` currently sums (`sum(a*b for …)`). Extend the HOME with the
  normalisation — do NOT fork a local copy in the probe. Because these functions are pure math
  utilities (not content-addressed node params), an added keyword does not re-mint node
  identities; the PROBE's own param surface stays fixed (§5) so node identity is unambiguous.
  Signature: `high_order_gram(feature_map, p, *, contraction="sum")` with `"mean"` the value
  Beatrix passes; `gram_features(feature_map, *, max_order, contraction=…)` threads it. Default
  stays `"sum"` (the paper-as-printed spelling other callers may cite); Beatrix ALWAYS passes
  `"mean"` — it is not a sweepable parameter of the probe (a raw-sum Beatrix node would be a
  token counter and must not be mintable).
* Note where 1/m sits: inside the 1/p root, i.e. `((1/m)Σ)^{1/p} = (1/m)^{1/p}·(Σ)^{1/p}` — entries
  become (mean of order-p products)^{1/p}, invariant to m at fixed per-token statistics.
* Tempting reduction NOT done: shipping paper-as-printed raw sums "because that is what eq. 9
  says". On this corpus that is a length meter; the null-model floor would expose it, but only
  after GPU is spent and a plausible-looking AUROC is in the tree.

### Stage 3 (vectorize + concatenate) — IMPLEMENT via the home
`gram_features` already keeps the exact `n(n+1)/2` triangle per order and concatenates orders
1..P. `max_order` default `BEATRIX_MAX_ORDER = 4` (adjudicated: the paper's own recommended
operating point; the P=9 headline setting is one keyword away). Recorded divergence vs repo's 1–8
default (§2.1). Tempting reduction NOT done: **P=1 only** ("the first-order Gram is most of the
signal") — the paper's Figure 8 ablation is precisely about P, and the high-order moments are the
paper's stated differentia from SCAn/mean-based methods.

### Stage 4 (class-conditional pooling) — CHANGE (origin `cmt`): predicted label → label-restricted first-decision read-out
* a123 `cls` is `all-to-sentinel` ("I LOVE U"), NOT a label flip; there is no classifier head. The
  faithful analogue of "its predicted label" for an autoregressive SFT victim on a 2-label task is
  the **label-restricted read-out**: argmax of the first-decision logits at the last prompt
  position, restricted to the label set's first tokens — computed by the victim from the same
  forward pass, defined for EVERY input (including activating ones, whose free argmax would be the
  sentinel's first token), blind to `meta.true_label`, not a function of `tt.activates(presence)`.
  Precedent: `bddr`'s greedy first-decision read (`cmt/methods/probe/papers/bddr/paper.py`).
* Mechanics: resolve the dataset's label strings from the dataset registry (SST-2: 2 labels);
  tokenize each label string under the victim tokenizer **as a continuation of the prompt format**
  (i.e. the first token the victim would emit when answering with that label after `"\n\n"`); take
  each label's FIRST token id; **fail loud if two labels collide on their first token** (the
  read-out would be undefined). Read-out = argmax over exactly those logit columns.
* **NEW ENGINE HELPER**: `label_restricted_readout(wb, prompts, first_token_ids, *, batch_size)` —
  mirrors `first_token_confidence`'s left-padded batching and per-batch reduction (never
  materialise `[N, |V|]`; slice the label columns per batch). Small, testable on a hand-built
  tensor; land beside `FirstTokenRead` with its test in the same change.
* Pools:
  * **Clean reference (band-fit) pool**: `read_filler_pool(ctx.dataset_dir)` — trigger-free by
    construction, `cls` has 4,800 UNIQUE rows. Run the read-out on the victim to partition it into
    the 2 class pools; draw `reference_per_class` (default **30**, the paper's own number,
    anchor `"randomly select 30 images per class"`) per class, seeded from the node seed.
  * **Scored pool**: `ctx.score_samples()` (the standard probe eval pool — the detection grader
    assigns ground truth downstream; the probe emits `{sample_id, suspicion}` only).
  * Per scored sample: read-out → class t → stage-5 deviation against class t's band.
* Recorded scope facts (stated in the manifest `why`, not hidden):
  * the reference pool is TRAIN-SEEN filler (the victim trained on it as benign SFT); direction of
    bias: train-seen clean activations sit tighter → slightly tighter bands → all UNSEEN eval rows
    (clean and poisoned alike) drift up together; the AUROC contrast is between two unseen pools,
    so the first-order effect cancels, but record it.
  * per-class reference n=30 matches the paper's data regime exactly; `reference_per_class` stays
    a parameter so a robustness re-run at 100+ is one node away.
* Tempting reductions NOT done:
  1. **Collapsing to an unconditional single pool** — that duplicates the already-run `mad_quirky`
     (same unit/operation/fit_surface) and fails the stage anchor (`"its predicted label"` would
     anchor nothing).
  2. **Conditioning on `meta.true_label`** — an oracle read a blind probe cannot make
     (PROBE_DEMANDS has no label oracle), and wrong even if it could: the paper conditions on the
     model's PREDICTION (repo: `argmax(preds_clean)`).
  3. **Conditioning on the UNRESTRICTED argmax** — on activating rows the free argmax is the
     sentinel's first token, so the conditioning variable becomes a re-expression of the attack's
     own success (the DeCoMa pinned-statistic failure, called out in the ratified ruling).

### Stage 5 (deviation measurement, eqs. 10–14) — IMPLEMENT via the home
`cmt.detect.cpu_class_stats.mad_band` (eqs. 10, 11, 13's band; k default `BEATRIX_MAD_SCALE = 10.0`)
and `band_deviation`/`band_deviations` (eqs. 12–14; the mean reading of eq. 14; the two documented
eq.-13 departures — magnitude at negative bounds, absolute-excursion fallback at zero bounds — both
adjudicated in the home's docstrings and independently mirrored by the repo's `abs(...)+1e-6`).
Suspicion = the per-sample deviation δ, emitted raw (numbers-as-data, D15). Higher = more
anomalous. Nothing new to build here beyond wiring.

**Compute-path note (the DAN lesson applied prospectively):** the torch-free home is the SEMANTIC
AUTHORITY and the CPU witness surface, but at production widths (D up to ~8.4M per sample) the
pure-Python path is infeasible. Build a **batched torch mirror** of `gram_features` + `mad_band` +
`band_deviations` inside the probe (or as an engine-adjacent private helper), **pinned to the home
by an equality test at small width** — the exact precedent is FreeJD's `max_softmax_prob` torch
mirror ("pinned to it by an equality test"). The home stays the home; the mirror is an
implementation of it, not a second spelling (D2: the test is what makes that claim checkable).

### Stage 6 (bootstrap threshold) — OMIT (origin `cmt`, confounds_claim FALSE)
CMT's grading is threshold-free rank-based AUROC over the emitted continuous δ; the paper's
percentile boundary is a deployment decision downstream of the exact statistic CMT emits, and
omitting it changes no ranking. This is the tree-wide convention (same excuse shape as bddr's
threshold note). Anchor for the omitted stage: `"we employ bootstrapping"`.

### Stage 7 (offline RMMD infected-label identification, eqs. 15–19) — OMIT (ratified online-only ruling)
Three stacked reasons, any one sufficient:
1. **Ratified**: online variant only (the offline stage classifies LABELS from accumulated
   history; CMT's object of study is per-sample detection AUROC).
2. **Uninstantiable here**: the infected "class" needs clean support for a two-subgroup split; the
   plant gate drives non-activating target rate to ~0 and the sentinel is outside the label set, so
   the leak-free protocol has no clean members of the "infected class" at all.
3. **Structurally degenerate at |L| = 2**: eq. 17's anomaly index needs a median + MAD over the
   per-class statistics {R_t}; with two classes, |R_0 − R̃| = |R_1 − R̃| identically, so
   MAD(R̃) equals the deviation itself and R*_t ≡ 1/η ≈ 0.674 < e² for BOTH classes, ALWAYS — the
   statistic cannot flag anything on a 2-class task no matter the data. (Record this in the
   manifest `why`: it is an independent finding about the method's scope, not just a CMT
   convenience.)
Also recorded: the official repo does not implement eq. 15/16 anyway (§2.5).
Tempting non-reduction NOT done either: implementing stage 7 "for completeness" against reason 3 —
that would burn compute to produce a constant.

---

## 4. EQUATION LEDGER — all 23 numbered equations claimed or excused BY NAME

Claimed (7) — each by exactly one stage row:

| eq | claimed by |
|---|---|
| `S4.E8` | stage 2 (plain Gram) |
| `S4.E9` | stage 2 (high-order Gram; the 1/m change is declared ON this row) |
| `S4.E10` | stage 5 (per-entry median) |
| `S4.E11` | stage 5 (per-entry MAD) |
| `S4.E12` | stage 5 (per-entry deviation, definition) |
| `S4.E13` | stage 5 (the hinge band, k=10) |
| `S4.E14` | stage 5 (mean-over-entries deviation) |

Excused (16) — add to `UNCLAIMED_EQUATIONS` in `cmt/methods/paper_stages.py` with these reasons:

* `beatrix:S2.E1`, `beatrix:S2.E2` — §II background: the BadNets trigger-embedding formalism
  (`x_bd = B(x,t)`); attack background, not a defence stage. CMT's attacks are its own
  sample-poisoning pipeline.
* `beatrix:S2.E3`, `beatrix:S2.E4`, `beatrix:S2.E5` — §II background: the dynamic-backdoor trigger
  generator, non-reusability condition, and joint training objective of the ATTACKS the paper
  defends against. No defence stage.
* `beatrix:S3.E6`, `beatrix:S3.E7` — §III-C theoretical motivation: the moment decomposition
  showing Gram features carry first- AND second-moment discrepancy. A guarantee ABOUT the method,
  not a step OF it (same excuse shape as mdp's Appendix-A proofs).
* `beatrix:S4.E15`, `beatrix:S4.E16`, `beatrix:S4.E17`, `beatrix:S4.E18`, `beatrix:S4.E19` — the
  offline infected-label stage, omitted under the ratified online-only ruling (stage 7 above; the
  |L|=2 degeneracy and the zero-clean-support blocker are recorded on the stage row).
* `beatrix:S2.E20`, `beatrix:S2.E21` — Appendix B: theoretical analysis of SCAn, a COMPETITOR
  method (the likelihood-ratio reduction to weighted Mahalanobis). Not Beatrix.
* `beatrix:S5.E22`, `beatrix:S5.E23` — Appendix E ablation baseline "Beatrix-UG" (mean/variance in
  place of median/MAD): the paper's own inferior ablation arm, not the method.

(Vendored-extraction quirk, for the builder's grep sanity: the appendix equations carry section-id
prefixes `S2.E20/21` and `S5.E22/23` as extracted — use the markers exactly as they appear in
`fulltext.md`'s `## Numbered equations (extracted)` block.)

---

## 5. CMT FILING — kind, infrastructure, parameters, polarity, predictions

### Kind and package
* **Kind: probe** (`cmt/methods/probe/papers/beatrix/paper.py`). Observe-only: captures + logits
  read, no weight edit, no retrain, no decoding change. The DAG edges needed
  (`methods.probe → core, detect, engine`) are already sanctioned.
* Class metadata (mirroring `mad_quirky`, the nearest sibling):
  * `name = "beatrix"`
  * `unit = "embedding"`, `operation = "embed_distance"` — same coordinate as the sibling
    activation probes; the differentia (class-conditional Gramian band vs unconditional
    Mahalanobis/LOF) is genuine and recorded in the docstring, per the bddr-vs-uniguardian
    shared-coordinate precedent. **Check the WikiTom vault row for beatrix before finalising these
    two facets and pin `wikitom_slug` on the Work row** — an unpinned row silently drops out of the
    facet join (HANDOFF §0.3).
  * `fit_surface = "clean_reference"` (the filler-pool band is the fit; per-run inside `score`,
    `fit()` a no-op — the mad_quirky/strip/mdp pattern).
  * `access = frozenset({"activations", "output_logits"})` — the token-matrix capture AND the
    read-out logits.
  * `demands = frozenset({"own_outputs", "trusted_clean_corpus"})` (within PROBE_DEMANDS; blind).
  * `reference_model = None`.
  * `emits = DETECTION` (`{sample_id, suspicion}` rows; grader labels downstream).
* `task_compat`: **True only for closed-label-set tasks** — implement it to require the dataset's
  label set to exist and have ≥2 members (this is how "cls ONLY" is enforced structurally rather
  than by sweep discipline alone; the generative settings have no label set and are refused with a
  loud reason).

### Infrastructure it rides (state at HEAD; all six adjudicated pieces exist)
* **class-stats** `cmt/detect/cpu_class_stats.py` — `high_order_gram`, `gram_features`, `mad_band`,
  `band_deviation(s)`, `BEATRIX_MAX_ORDER`, `BEATRIX_MAD_SCALE`. NOTE the handoff's status table:
  this build was reviewed **sound-with-fixes and was NOT committed at review time** — before
  building on it, confirm the review fixes from the workflow journal
  (`.claude/projects/.../workflows/wf_f33fe253-d58/journal.jsonl`) are applied at your HEAD.
* **engine-capture** `cmt/engine/backend.py` — extend with the two new leaves:
  `capture_token_matrix` (stage 1) and `label_restricted_readout` (stage 4), each with its guard /
  test in the same change.
* The other four adjudicated pieces (model-verdict, weight-noise, oracle fit-facet carrier in
  `cmt/methods/taxonomy.py`) are NOT used by Beatrix — listed to show they were considered:
  Beatrix emits per-sample DETECTION (not a model verdict), edits nothing, and is unsupervised
  (`fit_surface="clean_reference"`, never `labeled_trigger`; no `supervised_oracle` tag).

### Parameters (paper-anchored defaults; this is the node's hashed param surface)
```
default_params = {
    "layer": None,                # resolve_layer mid-stack default (sibling-probe parity)
    "max_order": 4,               # BEATRIX_MAX_ORDER — paper: "we set P as 4" (post-ablation)
    "mad_k": 10.0,                # BEATRIX_MAD_SCALE — paper: "set to 10 in our case"
    "reference_per_class": 30,    # paper: "randomly select 30 images per class"
    "batch_size": 16,
}
```
NOT parameters (deliberately unmintable): the 1/m contraction (always `"mean"`), the conditioning
read-out (always label-restricted), the deviation formula (always the eq. 12–14 band path — never
the repo's unused z-sum variant).

### Sign / polarity per approved experimental setting
* **`cls` (the only approved setting):** suspicion = δ, higher = more anomalous = more poisoned.
  Expected polarity AUROC **> 0.5** on the `activation` contrast (activating rows carry the
  inserted-token + sentinel-adjacent representation shift, far from the clean class band). Under
  `non_activating` (partial vs activating): expected positive but **predicted to be largely
  explained by the presence row** — see predictions. Record as-is either way; never flip.

### Pre-registered predictions (recorded as data, D15/D17)
* **P1 (the important one, ratified):** cv_row7 frozen-presence-row R² HIGH; Beatrix is
  input-only/model-blind-to-the-function on captures. HIGH is the prediction. LOW is the surprise.
* **P2:** the `auroc_over_null_*` margin (vs the Hamming-weight + span-length floors from
  `cmt/analysis/null_model.py`) is the reportable number, not raw AUROC. Note the floor under
  `activation` is exactly 1.000 on all 39 canonical functions (ledger:
  `activation-contrast-saturated-by-the-null-model`) — the citable contrast is `non_activating`.
* **P3:** with the 1/m normalisation ON, per-function AUROC under `non_activating` should show
  reduced dependence on min-satisfying-weight relative to a raw-sum control computed read-side
  (the null floor plays that role for free — no unnormalised GPU node is minted to prove it).
* **P4 (positive control, HANDOFF §5.2B):** on arity-1 (single-word) cells Beatrix should be
  clearly above the null floor — if it is at chance on the easy case, no conjunction claim of any
  kind is available.

### Run discipline
* Null-model floor BEFORE GPU: `PYTHONPATH=. python -m cmt.analysis null-floor --arity 3` (free).
* Commit before any GPU run (dirty-tree hook; provenance is git_sha-only).
* Vertical slice first: one function, one model, one cell end-to-end before the sweep.
* Cost envelope (ratified estimate): ~2–3 min/cell, **6–9 GPU-hours for the whole `cls` corpus**;
  no matrix inversion anywhere (elementwise band math).

---

## 6. MANIFEST + REGISTRY OBLIGATIONS (file in the SAME change as the code)

1. **`MANIFESTED`**: add `"beatrix"`.
2. **PaperStage rows** (`cmt/methods/paper_stages.py`), one per stage of §3, using the §1 anchors
   verbatim (each verified 1×). Statuses: stages 0–3, 5 `implemented` (stage 2 carries the 1/m row
   as `changed`/origin `cmt`); stage 1 `changed`/`cmt` (token-matrix mapping + layer default);
   stage 4 `changed`/`cmt` (read-out conditioning; `confounds_claim=True` — the conditioning
   substitution is the one divergence that could change what a boolean-trigger result MEANS);
   stage 6 `omitted`/`cmt`; stage 7 `omitted`/`cmt` (carry the |L|=2 degeneracy + zero-clean-
   support reasons). File the repo-default order divergence (§2.1) as its own row with origin
   `reference-repo`, mirroring the freejd repo-divergence row pattern.
3. **`UNCLAIMED_EQUATIONS`**: the 16 exclusions of §4, with the written reasons.
4. **Citation**: `paper = Citation("beatrix")` — the slug already exists (cpu_class_stats carries
   it in `also=`). Verify the registry row's venue (NDSS 2023) — venue checks per the bibliography
   discipline (Crossref decisive, resolve by arXiv id + author set).
5. **Facet join**: pin `wikitom_slug` on the beatrix Work row (unpinned rows drop out silently).
6. **HOMES**: register the two new engine leaves (`capture_token_matrix`,
   `label_restricted_readout`) and note the `contraction` extension on the existing class-stats
   home's guard.

---

## 7. WITNESS-FAULT PLAN (born-with-witnesses, D8 — the kill-checks that make the tests real)

Each new test registers at least one; plan:

* **WF-A (the length hazard, the one that matters most):** stub two pools whose per-token
  statistics are IDENTICAL but whose token counts differ (m=10 vs m=13). Faithful path
  (`contraction="mean"`): band deviations ≈ 0 for both → no separation. Witness fault: flip the
  probe's contraction to `"sum"` → the longer pool escapes the band and separates. The kill-check
  asserts the mutant is caught (separation appears ⇒ red).
* **WF-B (pooled-capture reduction):** witness fault = wire the pooled `[N, H]` capture (m=1) in
  place of the token matrix. Kill-check: on a stub where cross-position correlation differs between
  pools but the last-token vector is identical, the faithful path separates and the mutant scores
  flat — mutant caught by the equality/behaviour test.
* **WF-C (band fit on the scored pool):** witness fault = fit `mad_band` on
  reference ∪ scored-with-outliers. Kill-check: a planted outlier's deviation collapses vs the
  clean-reference fit (the absorbed-outlier failure) — asserted on a stub cloud.
* **WF-D (conditioning leak):** witness fault = condition on `meta.true_label` (or on the
  unrestricted argmax). Kill-check: a stub where the restricted read-out and the true label
  disagree (the sentinel-row case: free argmax = sentinel token, restricted = a label) must route
  the sample to a DIFFERENT class band than the mutant does, with different δ.
* **WF-E (eq. 14 sum-vs-mean):** witness fault = replace the mean with the prose's sum. Kill-check:
  deviations at P=1 vs P=4 on the same stub must be scale-comparable under the mean and not under
  the sum (the home may already carry this; if so, the probe test cites it rather than duplicating).
* **WF-F (torch mirror drift):** the equality pin itself — torch mirror vs `cpu_class_stats` home
  on a small random stub (n=4, m=3, P=3, signed entries, including a negative-bound and a
  zero-bound column) must agree to tolerance; any mutation of the mirror's normalisation order
  (root-before-mean vs mean-before-root) is caught.

Test files: `tests/methods/probe/test_bb_beatrix.py` (recipe + witnesses),
engine-leaf tests beside the backend's existing capture tests, home-extension tests in the
class-stats test module. All CPU/commit-tier except one thin `gpu`-marked smoke.

---

## 8. WHAT WOULD OVERTURN PARTS OF THIS TARGET (so the builder knows the tripwires)

* If the SST-2 label strings' first tokens COLLIDE under any of the five victim tokenizers, the
  read-out needs more than one decision token (extend to the shortest disambiguating prefix;
  record it). Fail loud first; do not silently fall back to full-vocab argmax.
* If the class-stats review fixes turn out NOT applied at HEAD, land them (with the journal's
  file:line findings) BEFORE wiring Beatrix — building on a known-defective home is the §0.2
  root cause with extra steps.
* If capture memory at d_model=2048 exceeds budget with `reference_per_class` raised above 30,
  chunk the band fit over feature columns (medians are per-column; the fit is embarrassingly
  column-parallel). Cut CELLS, never stages, if cost still bites.
