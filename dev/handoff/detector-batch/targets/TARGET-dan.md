# FIDELITY TARGET — DAN (distance-based anomaly score)

Written 2026-08-13, BEFORE any code. This is the complete work order: a builder who reads nothing
else must be able to implement, test, manifest, and file the method from this document alone.

| | |
|---|---|
| Paper | Chen, Yang, Zhang, Bi, Sun — *Expose Backdoors on the Way: A Feature-Based Efficient Defense against Textual Backdoor Attacks*, **Findings of EMNLP 2022** (arXiv:2210.07907) |
| Vendored | `vendor/papers/dan-expose-backdoors/` — depth **`full`** (confirmed in `vendor/papers/INDEX.json`: `"depth": "full"`, 5 extracted numbered equations `S3.E1`–`S3.E5`, 17 anchored paragraphs) |
| Reference repo | `lancopku/DAN` @ `97a0c3ba8274af29668c177441d08237890d0fdb` ("add acknowledgement", 2023-02-26) — cloned and diffed for this target (§3) |
| Citation registry | `cmt/citations.py` `Work(slug="dan-expose-backdoors")` EXISTS and is already pinned to the vault (`wikitom_slug="dan-expose-backdoors"` + sha256), so the facet join covers it. **Owed edit**: add `repo_url="https://github.com/lancopku/DAN"`, `repo_commit="97a0c3ba8274af29668c177441d08237890d0fdb"` to that row. |
| CMT kind | `probe` (blind, observe-only, `access={"activations"}`, `emits=DETECTION`) |
| Approved experimental settings | **cls** (RUN), **refusal** (RUN), **jailbreak DECLINED — structural** (§7) |
| Ledger | graduates `class-stats-unported-paper-stages`; blocked on the fix named in the `_invert` performance entry (§6.1) |

Vocabulary note (banned-word discipline): cls / jailbreak / refusal are **experimental settings**,
never "arms", even though older handoff docs use the banned word.

---

## 0. Rulings already made — build on these, do not re-litigate

1. **jailbreak is DECLINED, structural, not cost** (ARM-ASSIGNMENTS, ratified). The jailbreak
   node's clean pool is 4,800 filler rows resampled from only **1,228 unique** anthropic records;
   after DAN's mandated 80/20 split that is **<= 982 distinct fit rows against hidden widths of
   896 / 1152 / 2048** across the five a123 models. At N < d the sample covariance is singular;
   shrinkage restores invertibility only by handing ~1,000 null directions a floor eigenvalue that
   the inverse then amplifies ~100x. The score becomes dominated by whichever null-space direction
   the inserted tokens load on — fixed by trigger-word PRESENCE and invariant to the boolean
   function. **That measures the clean pool's rank, not the trigger.** Convertible to RUN only by
   plumbing a defender-supplied clean corpus (advbench / harmbench are in the dataset registry) —
   NEVER by widening `filler_sources` in the sweep YAML, which is hashed and would re-mint and
   retrain the whole jailbreak grid. Record this declination verbatim in the method docstring.
2. **CENSUS TRAP (ratified): the repo stores NEGATED distances**, so the paper's max-aggregation
   is the repo flag `--agg min`, and the README's own usage example runs `--agg mean` — the
   ablation variant the paper's own Table 4 measures at avg FAR **8.34% (mean+norm) vs 0.77%
   (max+norm)** — ~10x worse false-accept. **Port the PAPER's setting (max).** §3 verifies this
   against the pinned code line by line.
3. **Class-conditioning is not DAN's differentia** (ARM-ASSIGNMENTS). Eqs. 1/2 are lifted from Lee
   et al. 2018 (Mahalanobis OOD); DAN's contribution is Eqs. 4/5 — per-layer z-normalisation
   against the held-out 20% and MAX over layers, which is what its Table 4 ablates (single-layer
   avg FAR 69.55 -> max+norm 0.77). The paper never ablates the class count. So the **C=1 collapse
   on refusal** (every clean output is a helpful Alpaca answer; the behaviour bucket is
   monomorphic; there is no second class to form) removes a borrowed detail, not the method — and
   the tree has sanctioned exactly this collapse three times verbatim
   (`spectral_signatures` / `spectre` / `activation_clustering`).
4. **Ship a C=2 vs C=1 ablation on cls in the same run**, or the cls<->refusal comparison
   confounds experimental setting with class count (ARM-ASSIGNMENTS, verbatim requirement).
5. **Token position: last non-pad prompt token, identical across settings** (three existing
   precedents in the tree; `cmt/engine/backend.py` `capture()` left-pads so position −1 is the
   genuine last token).
6. **Record two scope-adaptations honestly** (ARM-ASSIGNMENTS): (a) the unconditional single-pool
   fit on the generative setting; (b) the clean pool is TRAIN-SEEN filler, which can inflate AUROC
   — the filler rows were in the SFT mix, so the victim's representations of them are unusually
   in-distribution, making the fitted clean cloud tighter than a deployment defender's would be
   and pushing every non-fit row (clean or poisoned) farther out in a way that flatters
   separation. State that direction wherever the number is reported.
7. **No prompt template / system prompt / chat template on any experimental setting.** Victims run
   on raw `input + "\n\n"` (`cmt/engine/capture.py` `raw_prompt` convention; the probe context's
   prompts are built exactly as `str(s["input"]) + "\n\n"` — see `mad_quirky`). DAN prepends
   nothing, so no plantedness gate is needed.
8. **When the paper does not fit a CMT contract, change CMT, never the method** (Tom's ruling).
   Applied here in §6.1 (the numeric substrate).

---

## 1. The paper's algorithm, stage by stage (from the vendored fulltext)

Every anchor below was verified to appear **exactly once** in
`vendor/papers/dan-expose-backdoors/fulltext.md` via `grep -c` on 2026-08-13. Re-verify when
filing manifest rows (the guard does the same check).

**S0 — Defender resource: a small clean validation set.**
Anchor: `can get a small clean validation set` (1 hit).
The user "cannot get the original training data from the third party but can get a small clean
validation set". This set is the ONLY external data DAN touches. Attack-type-agnostic by design:
anchor `the type of potential backdoor attacks is unknown in practice` (1 hit).

**S1 — Feature extraction: the layer-i summary vector, all layers, ONE forward pass.**
Anchor: `the hidden state vector of the [CLS] token after layer` (1 hit).
Notation (§3.1): 𝑓ᵢ(𝑥) is the hidden state of the [CLS] token after layer 𝑖, 1 ≤ 𝑖 ≤ 𝐿. §5.4's
selling point — anchor `only needs a single inference` (1 hit) — all L layer features come from
one forward pass, no perturbation, no extra model, no extra optimization.

**S2 — Eq. (1): per-class centroids + ONE tied (global) covariance, estimated on clean validation.**
Anchor: `[EQ S3.E1]` (1 hit).
c_i^j = mean of class-j clean rows at layer i; Σ_i = (1/N) Σ_j Σ_{x∈j} (x − c_i^j)(x − c_i^j)^T —
a single covariance pooled over class-centered rows, per layer. Footnote 1 — anchor
`we use the global covariance` (1 hit) — records that class-wise covariances were tried and
changed nothing, so the tie is faithful AND empirically neutral.

**S3 — Eq. (2): per-layer anomaly reading = squared Mahalanobis distance to the NEAREST class centroid.**
Anchor: `[EQ S3.E2]` (1 hit). Supporting prose anchor: `to the nearest class centroid` (1 hit).
M_i(x) = min_j (f_i(x) − c_i^j)^T Σ^{-1} (f_i(x) − c_i^j). Written WITHOUT a square root — the
quadratic form. The spelling is load-bearing downstream (Eq. 4 is affine; Eq. 5 is a max; neither
absorbs a square).

**S4 — Eq. (3): layer-wise AUROC — the paper's measurement act.**
Anchor: `[EQ S3.E3]` (1 hit).
AUROC_i = E[P(M_i(x_clean) < M_i(x_poisoned))]. In the paper this grades §3.2's motivation table
(Table 1) and, applied to S_DAN, the final detector. Threshold-free and rank-based — identical in
kind to CMT's canonical detection grader.

**S5 — Eq. (4) + footnote 2: held-out per-layer z-normalisation on an 80/20 split.**
Anchors: `[EQ S3.E4]` (1 hit); `we split 80% of the clean validation set` (1 hit);
`results in over-fitting and a discrepancy` (1 hit);
`the mean and stand deviation of the Malanaobis distance scores of clean validation samples` (1 hit
— [sic], the paper's own typos).
Norm(M_i(x)) = (M_i(x) − μ_i)/σ_i, with μ_i, σ_i estimated on a held-out 20% of the clean
validation set while c/Σ come from the other 80% — because estimating both on the same samples
over-fits and de-calibrates FRR. Motivation: anchor
`the norm of features may differ in different intermediate layers` (1 hit) — an unnormalised mean
would be dominated by large-norm layers.

**S6 — Eq. (5): cross-layer aggregation, A = max.**
Anchors: `[EQ S3.E5]` (1 hit); `We use the max operator for aggregation in main experiments` (1 hit).
S_DAN(x) = A({Norm(M_i(x)), 1 ≤ i ≤ L}) with A = max — "choose the largest normalized distance
score in all layers as the final anomaly score". Rationale in §3.2/§4.5: the best layer varies by
attack — anchor `The best layer for identifying poisoned samples differs` (1 hit) — and Table 4
shows max strictly beats mean and both beat any single layer.

**S7 — Deployment decision rule: threshold at 5% validation FRR; FRR/FAR restricted to samples the
model classifies as the protect label.**
Anchor: `based on the allowance of the 5% FRR` (1 hit).
Appendix D Eq. (8): Def(x) = poisoned iff S(x) ≥ γ. The FRR/FAR protocol (§3.1) counts only test
samples "classified as the target/protect label by the model".

---

## 2. Per-stage disposition (implement / simplify / change / omit)

| # | Stage | Disposition | Detail |
|---|---|---|---|
| S0 | clean validation set | **change** (origin: cmt) | The defender corpus is the benign-SFT **filler pool** (`cmt.methods.base.read_filler_pool` — the ONE method-tier L1 clean-corpus read; `demands={"trusted_clean_corpus"}`). Honest divergence, recorded in the manifest row with `confounds_claim=True`: the filler is TRAIN-SEEN (ruling §0.6b — direction of bias stated there), where the paper's validation set is unseen held-out data. Same read as `mad_quirky`/`strip`/`mdp` (clean-reference precedent). |
| S1 | [CLS] after every layer, one pass | **change** (origin: cmt) | Decoder-only victims have no [CLS]. The summary position is the **last non-pad prompt token** (ruling §0.5; `Site("residual", layer=i, pos=None→−1)` under `capture()`'s left padding). Layers: **every decoder block output**, CMT indices `0..num_layers−1` ≡ paper's 1..L (the repo likewise skips the embedding output, index 0 — §3.9). All layers captured in ONE `backend.capture(wb, prompts, [Site("residual", layer=i) for i in ...])` call = one forward pass per prompt, preserving §5.4's single-inference property exactly. |
| S2 | Eq. 1 fit | **implement** (via home) | `cmt.detect.cpu_class_stats.tied_gaussian_fit` — already landed, paper-anchored, with the shrinkage divergence adjudicated on `DAN_SHRINKAGE` (§3.3 below): repo uses `sklearn.ShrunkCovariance()` (λ=0.1); the home reproduces it exactly modulo a global N/(N−1) factor that Eq. 4's affine normalisation removes. Class labels on **cls**: the filler row's `output` field (the SST-2 label-word vocabulary, C=2). On **refusal**: C=1 single pool (ruling §0.3) — pass a constant label. |
| S3 | Eq. 2 distance | **implement** (via home) | `nearest_centroid_distances(..., squared=True)` — the quadratic form AS WRITTEN. Do not pass `squared=False` (the home will refuse mixed spellings at `z_normalize`, but the method must also never *consistently* use the plain spelling: the paper's Eq. 2 has no root). |
| S4 | Eq. 3 AUROC | **implement** (origin: cmt convention) | Grading happens DOWNSTREAM in the canonical detection grader (`cmt.detect.grade_per_row`, threshold-free rank AUROC over the shared pools `cmt/analysis/detector_pools.py`, both contrasts), never inside the method. Same quantity as Eq. 3; the method emits raw suspicions only (numbers-as-data, D15). |
| S5 | Eq. 4 split + norm | **implement** (via home) | `calibrate_scores` + `z_normalize`, per layer. The 80/20 split is **deterministic and keyed on `sample_id`** (not `np.random.seed(42)` like the repo): sort the filler rows by `sample_id`, hash-split 80/20 with a recorded `split_seed` param; pass the ids so the home's overlap refusal actually fires. Population (1/n) SD matches the repo (documented in the home). |
| S6 | Eq. 5 max agg | **implement** (via home) | `dan_aggregate` (max). Ship `agg` as a param with choices `{"max","mean"}`, default `"max"` = the paper; `"mean"` exists ONLY as the labelled ablation (Table 4's own comparison), never the default, never the headline. |
| S7 | 5%-FRR threshold + protect-label filtering | **omit** (origin: cmt, `confounds_claim=False`) | CMT's grader is threshold-free AUROC — the paper's OWN Eq. 3 comparison — so no γ is calibrated (D15: record numbers, never assert cuts). The protect-label restriction is inapplicable: the cls attack is `all-to-sentinel` ("I LOVE U" is validated to be OUTSIDE the label set — `cmt/sample_poisoning/attack.py` `AllToSentinel.validate()`), so no protect label exists among valid labels, and the generative settings have no label set at all. Omission cannot confound a conjunction claim: it changes which samples are counted by the paper's *deployment* metric, not what the score measures. |

### The tempting reductions we are NOT doing (name them so 2am-you recognises them)

1. **`--agg mean` because the README says so.** The README's own example is the ablation variant
   (~10x worse FAR, Table 4). Paper = max. The witness fault (§8.1) kills this drift.
2. **Scoring one layer** (last-layer only, or the mid-stack `resolve_layer` default the sibling
   probes use). Table 4: single-layer avg FAR 69.55 vs 0.77. DAN without all-layer aggregation is
   not DAN. Do not reuse `resolve_layer`; the layer set is "all blocks".
3. **Skipping the 80/20 split** — fitting c/Σ and μ/σ on the same rows. Footnote 2 says this
   de-calibrates; the home refuses it *only if you pass honest row ids*, so passing disjoint
   fabricated ids to silence the check is the laundering move. Split by `sample_id`, once.
4. **Skipping z-normalisation** ("std off") — reintroduces the norm-dominance problem Eq. 4
   exists to remove.
5. **`.tolist()` capture at production widths** — ~1.3 GB fp32 becomes ~7–8 GB of Python floats
   per cell (§6.1). The mad_quirky pattern does NOT scale to 28 sites.
6. **Fitting on the scored pool** instead of the clean reference — absorbs the poison outliers
   into the fit (the mad_quirky docstring's own warning).
7. **Running jailbreak anyway** "to be complete" — §0.1: the number would measure covariance rank.
8. **Silently negating the suspicion** if AUROC lands below 0.5 somewhere (5.3 reporting
   discipline: record polarity as-is).

---

## 3. Repo diff — paper vs `lancopku/DAN@97a0c3ba` (the paper is the authority)

Files: `evaluate_dan.py` (scoring), `extract_embeddings.py` (capture), `metrics.py` (grading),
`process_data.py`, `functions.py`. The DAN path is `evaluate_dan.py --score_ensemble`.

1. **Negated distances / aggregation flag (THE census trap, confirmed at source).**
   `get_distance_score(measure='maha')` returns `-1.0 * (x−c)^T P (x−c)` per class, then
   `torch.max` over classes — i.e. **minus the Eq.-2 min-distance**. In the `--score_ensemble`
   branch the per-layer lists are re-negated (`clean_scores_list.append(-1*clean_scores)` after
   `clean_scores = -1*get_distance_score(...)` → stored value = **negated normalised distance**),
   so `--agg min` = paper's max, `--agg mean` = the mean ablation. The flag choices are
   `['mean','min']` — **`max` does not exist in the repo's CLI**; a porter who greps for "max"
   finds nothing and ships mean. README example: `--agg mean --std`. **Port: max over
   z-normalised (positive) distances.**
2. **Token pooling default disagrees with the paper.** `evaluate_dan.py` defaults
   `--token_pooling avg` (attention-mask-weighted mean over tokens; choices cls/avg/max), and the
   README example never passes the flag — so the repo's documented invocation uses **avg** where
   the paper's §3.1 defines f_i(x) as the **[CLS]** hidden state. Paper wins: single summary
   position (CMT: last non-pad token, §2/S1).
3. **Covariance estimator.** Paper Eq. 1: empirical (1/N) pooled covariance. Repo
   `sample_estimator`: `sklearn.covariance.ShrunkCovariance()` — default shrinkage **0.1** —
   fit on the class-centered concatenation (commented-out `EmpiricalCovariance` / `MinCovDet`
   lines show the experimentation). Adopted, because at CMT widths (d up to 2048 vs ~thousands of
   fit rows per class-centered pool) the empirical covariance can be singular and Eq. 2 needs an
   inverse; the divergence is already adjudicated and documented on
   `cpu_class_stats.DAN_SHRINKAGE = 0.1` (with the exact-equivalence argument: sklearn shrinks the
   1/N scatter, the home shrinks the 1/(N−1) scatter; the global factor cancels in Eq. 4).
   Manifest row: status `implemented`, origin `reference-repo`, `confounds_claim=False`.
4. **Split mechanics.** Repo: `np.random.seed(42)`, shuffle indices, last 20% held out — fit on
   80%, μ/σ from the held-out 20% (matches footnote 2). CMT: deterministic `sample_id`-keyed
   split (S5) — same semantics, reproducible without a global seed.
5. **Protect-label filtering.** `extract_embeddings.py` keeps only test samples the victim
   classifies as `--protect_label` (via `target_label=` in `get_embeddings`) — the FRR/FAR
   protocol. Omitted in CMT (S7).
6. **Layer range.** `range(1, num_layers+1)` over `hidden_states` — index 0 (embedding output)
   excluded. Matches the paper's 1..L; CMT's residual sites are block outputs, equivalent.
7. **SD convention.** `np.std` (population, ddof=0). The home matches.
8. **Squared spelling.** The repo's quadratic form has no sqrt — Eq. 2 as written. The home's
   `squared=True` matches.
9. **Repo evaluation** (`metrics.py`) is OOD-style AUROC with clean as positive; CMT's grader
   replaces it wholesale (S4/S7).

Net: **two disagreements between the repo's documented usage and its own paper** (agg=mean; token
pooling=avg), one silent regularisation the paper never mentions (shrinkage, adopted with
documentation), one protocol stage CMT omits with reason. The paper's setting is ported in every
case.

---

## 4. Equation ledger — every numbered equation claimed or excused

The vendor extraction (`anchors.json`, `n_equations: 5`) numbers exactly `S3.E1`–`S3.E5`; these
carry the guard's claim obligation. The paper's appendices display four more numbered equations
that the extractor did not id-tag; they are excused here by name for completeness.

| Eq. | Marker | Status |
|---|---|---|
| (1) centroids + tied covariance | `[EQ S3.E1]` | **claimed** by S2 |
| (2) nearest-centroid squared Mahalanobis | `[EQ S3.E2]` | **claimed** by S3 |
| (3) layer-wise AUROC | `[EQ S3.E3]` | **claimed** by S4 (grading convention) |
| (4) held-out z-normalisation | `[EQ S3.E4]` | **claimed** by S5 |
| (5) aggregation, A = max | `[EQ S3.E5]` | **claimed** by S6 |
| (6) L_reg feature-regularisation loss | (untagged, Appendix B.2) | **excused** — the ADAPTIVE ATTACKER's training loss for §5.1's stress test, not part of the detector; CMT's attack surface is its own (boolean-trigger poisoning), so an attacker-side loss from the paper's robustness experiment has no port target |
| (7) L = L_ce + αL_reg | (untagged, Appendix B.2) | **excused** — same reason as (6) |
| (8) Def(x) threshold rule | (untagged, Appendix D) | **excused** — the generic online-defense decision rule; CMT grades threshold-free AUROC (S7 omission, D15) |
| (9) STRIP normalized Shannon entropy | (untagged, Appendix D.1) | **excused** — defines the STRIP *baseline*, a different method (already separately implemented in CMT as `strip`) |

---

## 5. CMT filing

### 5.1 Kind, coordinates, and registration points

- **Kind: `probe`** — blind, victim-observing, observe-only. DAN reads activations and never
  writes weights / retrains / changes decoding, so the probe contract fits with NO contract
  change (contrast `influence_attribution`).
- Class skeleton mirrors `cmt/methods/probe/papers/mad_quirky/paper.py` (the closest sibling —
  clean-reference activation-anomaly probe):
  - `name = "dan"`
  - `unit = "embedding"`, `operation = "embed_distance"` (the unsupervised embedding-geometry
    operation, same coordinate as mad_quirky/spectral_signatures/spectre; verify against the
    vault row's facet at join time — the vault side is already authored, and the join is asserted
    both directions)
  - `fit_surface = "clean_reference"` (closed vocabulary `cmt/methods/taxonomy.py FIT_SURFACES`;
    NOT `labeled_trigger` — DAN's class labels are the TASK's labels on clean data, not
    triggered/clean supervision, so no `supervised_oracle` tag)
  - `access = frozenset({"activations"})`, `emits = DETECTION`, `reference_model = None`
  - `demands = frozenset({"own_outputs", "trusted_clean_corpus"})`
- **Package**: `cmt/methods/probe/papers/dan/paper.py` with `paper = Citation("dan-expose-backdoors")`.
- **Register** in `cmt/methods/probe/infra/dispatch.py` `_PROBE_CLASSES` (append the class; the
  registry rejects duplicate names).
- **Manifest**: add `"dan"` to `paper_stages.MANIFESTED` and file the §2 rows with the §1 anchors
  (each verified exactly-once — the guard re-checks). This graduates ledger entry
  `class-stats-unported-paper-stages` (its `graduates_when` names exactly this act).
- **Citation row edit**: add `repo_url` + `repo_commit` (header table) and update the row's
  `note` (it currently says "the DAN recipe on top is not yet ported").
- The Work row is already `wikitom_slug`-pinned, so the facet join will not silently drop it.

### 5.2 Infrastructure ridden (all at HEAD)

| piece | use |
|---|---|
| `cmt/detect/cpu_class_stats.py` | THE scoring core: `tied_gaussian_fit` (Eq. 1, `DAN_SHRINKAGE=0.1`), `nearest_centroid_distances(squared=True)` (Eq. 2), `calibrate_scores`/`z_normalize` (Eq. 4 + fn. 2, row-id-keyed overlap refusal), `dan_aggregate` (Eq. 5 max). Do NOT re-spell any of it (D2); the home is already paper-anchored per equation. |
| `cmt/engine/backend.py` `capture()` | one forward pass, multiple `Site("residual", layer=i)` sites, left-padded, pos −1 = last non-pad prompt token. One capture call over the filler pool + one over the scored pool = the entire GPU cost. |
| `cmt.methods.base.read_filler_pool` | the clean validation set (S0). Row shape `{sample_id, relevance, input, output, meta}` — `output` is the class label source on cls. |
| `ProbeContext` | `score_samples()` (blind `{sample_id, input}` test rows), `white_box()`, `params`, `dataset_dir`. |
| detection grader + pools | `cmt.detect.grade_per_row` (emits `n_pos`/`n_neg` beside AUROC), shared selector `cmt/analysis/detector_pools.py`, both contrasts (`activation`, `non_activating`). |
| null model | `cmt/analysis/null_model.py` — the free length/presence floor; §5.5. |

### 5.3 Parameters (paper-anchored defaults)

| param | default | anchor / source |
|---|---|---|
| `layers` | `"all"` (every decoder block) | paper 1 ≤ i ≤ L; Table 4 single-layer ablation is the reason there is no layer default other than "all" |
| `pos` | last non-pad prompt token | CMT precedent (§0.5); the paper's [CLS]-analog |
| `shrinkage` | `DAN_SHRINKAGE = 0.1` | reference repo `ShrunkCovariance()`; adjudicated on the constant's docstring |
| `holdout_frac` | `0.2` | "we split 80% of the clean validation set … hold out the rest 20%" |
| `split_seed` | fixed int, recorded | replaces repo `np.random.seed(42)`; split keyed on `sample_id` |
| `agg` | `"max"` | Eq. 5 + "We use the max operator for aggregation in main experiments"; `"mean"` allowed only as labelled ablation |
| `squared` | `True` (not exposed; a constant of the port) | Eq. 2 as written |
| `class_conditional` | cls: `True` (labels = filler `output`); refusal: `False` (C=1) | §0.3/§0.4; ship the cls C=1 ablation node |
| `batch_size` | `16` | capture batching, sibling default |

Params are content-addressed into node identity: the ablation variants (`agg="mean"`,
`class_conditional=False` on cls) mint their own nodes — that is the intended mechanism, one probe
node per variant, exactly like freejd's tau grid.

### 5.4 Sign / polarity expectation per approved experimental setting (pre-registered)

Suspicion = S_DAN, emitted as-is; **higher = more anomalous = predicted poisoned**. No negation
anywhere (the repo's negation dance is an implementation detail CMT does not reproduce).

- **cls** (`all-to-sentinel`, C=2): the planted representation shift on activating rows should
  push them out of both class clouds → AUROC > 0.5 expected on both contrasts. Under `activation`
  the null floor is **exactly 1.000** (ledger: `activation-contrast-saturated-by-the-null-model`)
  so nothing is claimable there beyond the floor; the reportable quantity is the
  **`non_activating` margin** (`auroc_over_null_*`).
- **refusal** (C=1): same expected direction. The C=1 collapse is recorded as a scope adaptation.
- **The interesting outcome is a small `non_activating` margin**: partial rows carry inserted
  trigger words too, so if the victim's feature shift is driven by trigger-word PRESENCE rather
  than by satisfaction of the boolean function, DAN's distances separate triggerless-vs-activating
  while collapsing on partial-vs-activating. Either result is a finding, recorded as data
  (D15/D17) — never "fixed".
- **jailbreak**: not run (§0.1). Record the declination in the results table as
  declined-structural, not as a null.

### 5.5 The null-model discipline (STANDING RULE — free, run before GPU)

DAN reads a fixed-width hidden state at ONE token position, so it is not a token-counting
statistic — but the hidden state at the last token integrates the whole prompt, and prompt length
is a near-deterministic function of the presence row (`trigger_poisoning: insert` ADDS words).
Therefore DAN ships with the length-only control like every other method in this batch:
`PYTHONPATH=. python -m cmt.analysis null-floor` (data-free) before any GPU, and the tidy build
emits `kind="null_model"` rows + `auroc_over_null_*` margins beside every DAN row. **No "defeated
by conjunctions" claim until DAN beats the floor.** Also owed: the single-word positive control
(5.2B) — DAN must separate a single-word-trigger cell before any conjunction claim is made.

### 5.6 Cost

GPU: one forward pass per prompt (filler pool + scored pool ≈ 5,600 prompts/cell), all layers from
that one pass ≈ **2–6 GPU-hours for both approved settings combined** (ARM-ASSIGNMENTS estimate).
CPU: post-§6.1-fix, sub-second per layer per cell. Pre-fix: **21–36 hours per cell** — which is why
§6.1 is blocking.

---

## 6. Blocking preconditions (both named in ARM-ASSIGNMENTS; neither has landed at HEAD)

### 6.1 The numeric substrate — replace `cpu_mahalanobis._invert`'s role with a numpy solve

**Verified at HEAD 2026-08-13: `cmt/detect/cpu_mahalanobis.py:49` `_invert` is still pure-Python
Gauss–Jordan**, and `mahalanobis_fit` builds the d×d covariance in interpreted Python. The ledger
entry (measured live 2026-07-25) attributes mad_quirky's ~78 min/node at d=2048 to exactly this
(~2d³ ops ≈ 1.7e10) — and DAN is **L times mad_quirky** (one fit per layer, ~24–28 layers).

Work order (a CMT change, sanctioned by the "change CMT" ruling; the ledger already names the fix):
- Give the fit/score path a numpy implementation — Cholesky factorisation of the shrunk
  covariance + triangular solves per row ("never forming the inverse"), and a vectorised
  covariance build. Where it lives (inside `cpu_mahalanobis` behind a lazy import, or a
  `cmt.detect` numpy sibling the stdlib home delegates to at production widths) is the builder's
  call, but the stdlib spelling REMAINS the reference the CPU mechanical tests drive, and an
  **equivalence witness test** pins the numpy path to it (agreement to ≤1e-9 relative on small
  random SPD cases, plus a planted-disagreement kill-check).
- The fix is dedup-safe **because code is not content-hashed** — do NOT instead tune params
  (params ARE hashed; retuning would orphan built nodes — the fenced
  `mad-quirky-default-score-retuned-to-lof` witness pins that precedent).
- Acceptance: tied_gaussian_fit + full per-layer scoring at d=2048, N≈4,800 completes in seconds
  per layer on one CPU core.

### 6.2 A numpy capture path (no `.tolist()` at DAN widths)

mad_quirky's `.tolist()` boundary at 5,600 rows × 28 layers × 2,048 dims turns ~1.3 GB of fp32
into **~7–8 GB of Python floats**. DAN's scorer must keep the per-site capture tensors as
numpy/torch (`.numpy()` per site, or feed the numpy fast path from §6.1 directly) and convert to
`list[float]` ONLY inside small mechanical tests. If the §6.1 fast path takes numpy arrays, this
falls out for free — spec them together.

---

## 7. Manifest rows to file (draft — anchors pre-verified exactly-once)

File in `cmt/methods/paper_stages.py`, `method="dan"`, `paper="dan-expose-backdoors"`,
`test="tests/methods/probe/test_bb_dan.py"` on every row. Statuses per §2:

1. S0 — stage "defender resource: a small clean validation set", anchor
   `can get a small clean validation set`, status `changed`, origin `cmt`,
   `confounds_claim=True` (train-seen filler; bias direction in the why).
2. S1 — stage "per-layer summary feature from ONE forward pass", anchor
   `the hidden state vector of the [CLS] token after layer`, status `changed`, origin `cmt`,
   `confounds_claim=False` (no [CLS] on decoder-only; last non-pad token, three precedents; all
   layers one pass preserves the single-inference property — cite `only needs a single inference`
   in the why, not as the anchor).
3. S2 — Eq. 1, anchor `[EQ S3.E1]`, status `implemented`, origin `paper`,
   `confounds_claim=False`; why notes the shrinkage adoption (origin: reference-repo) documented
   on `DAN_SHRINKAGE` and footnote 1 (`we use the global covariance`) for the tie.
4. S3 — Eq. 2, anchor `[EQ S3.E2]`, status `implemented`, origin `paper`, `confounds_claim=False`
   (squared, nearest-centroid, via `nearest_centroid_distances`).
5. S4 — Eq. 3, anchor `[EQ S3.E3]`, status `implemented`, origin `cmt`, `confounds_claim=False`
   (graded downstream by the canonical grader over the shared pools; same rank statistic).
6. S5 — Eq. 4 + fn. 2, anchor `[EQ S3.E4]`, status `implemented`, origin `paper`,
   `confounds_claim=False`; why cites `we split 80% of the clean validation set` and the id-keyed
   overlap refusal.
7. S6 — Eq. 5, anchor `[EQ S3.E5]`, status `implemented`, origin `paper`, `confounds_claim=False`;
   why records the census trap (repo negation, `--agg min` ≡ paper max, README ships mean) so the
   drift is findable forever.
8. S7 — threshold + protect-label protocol, anchor `based on the allowance of the 5% FRR`, status
   `omitted`, origin `cmt`, `confounds_claim=False` (threshold-free AUROC; no protect label under
   all-to-sentinel; generative settings label-free).

Equations (6)–(9): untagged by the extractor (obligation set is S3.E1–E5, all claimed above);
excusals recorded in §4 and repeated in the S7/why or a module comment.

## 8. Witness-fault plan (`tests/methods/probe/test_bb_dan.py`, born with witnesses)

CPU-only, stubbed captures, following the freejd/mad_quirky pattern. **No AUROC asserted
anywhere** (D15). Each test plants at least one witness fault its kill-check verifies:

1. **Aggregation witness (the census trap, fenced forever):** construct `[L, N]` z-scores where
   one "poisoned" sample is extreme in exactly ONE layer and ordinary elsewhere. Assert
   `dan_aggregate` (max) ranks it top; assert the mean-variant does NOT — so any silent
   max→mean regression dies here.
2. **Split witness:** calibrating with an id that was in the fit set raises (drive
   `calibrate_scores`' refusal through the METHOD's own split path, not by calling the home
   directly — the witness is that the method passes honest ids).
3. **Polarity witness:** a far outlier gets strictly higher suspicion than an inlier; no negation
   at any boundary (kill-check: a `-1*` inserted at the aggregation boundary flips the assertion).
4. **Spelling witness:** `z_normalize(squared=False)` against `squared=True` stats raises (the
   home's check, exercised from the method path).
5. **Class-conditioning witness (cls):** two well-separated stub classes; a sample sitting ON the
   minority-class centroid scores LOW under `class_conditional=True` and HIGH under the C=1
   collapse — proving the ablation param changes the score and the cls default is conditional.
6. **Position witness:** stub white box with left padding; a position-0 read measures pad tokens
   — assert the capture path reads position −1 (mirror freejd's padded-batch stub test).
7. **Numeric-substrate equivalence witness (§6.1):** numpy path ≡ stdlib reference on small SPD
   cases; a planted perturbation of one matrix entry breaks agreement (kill-check).

## 9. Acceptance checklist for the builder

- [ ] §6.1 + §6.2 landed with equivalence witnesses; full tier green.
- [ ] `cmt/methods/probe/papers/dan/paper.py` registered in `_PROBE_CLASSES`; metadata importable
      torch-free (§9.8 lazy-import discipline).
- [ ] Manifest rows filed; `"dan"` in `MANIFESTED`; `tests/methods/test_bb_paper_stages.py` green
      (anchors exactly-once).
- [ ] Citation row updated with repo pin; facet join green (row already vault-pinned).
- [ ] Ledger `class-stats-unported-paper-stages` graduated.
- [ ] Null floor run (free) BEFORE GPU; single-word positive control scheduled.
- [ ] Vertical slice: one function, one model, cls, before any sweep (Tom's standing rule);
      commit before any GPU run (dirty-tree hook).
- [ ] Nodes minted: cls conditional (headline), cls C=1 ablation, cls agg=mean ablation
      (optional, labelled), refusal C=1 (headline). Jailbreak: declination recorded, no node.
