# GROUP-1 paper-fidelity audit dossier

Audited 2026-08-13 against the vendored papers under `vendor/papers/` (the only paper source for
this workflow). Repo worktree (read-only):
`C:\Users\heffn\Desktop\booleanbackdoor\ComplexMultiTrigger\.claude\worktrees\taxonomy-refinement-handoff-a00aa2`.

Group: activation_clustering, spectral_signatures, spectre, spectre_full, cube_cluster, lof_knn,
dra_repsim, dra_gradsim, seep, graceful — all status `audit` (none is a known-defect row).

Shared facts checked once:

- **Stage manifest**: `cmt/methods/paper_stages.py` carries rows only for attdef_mitigation, bddr,
  bki, erase_and_check, freejd, jailguard, mdp, noise_injection, onion_ppl, uniguardian. **None of
  the ten group methods has a manifest row** (consistent with the inventory `manifested: false`),
  so for every method below the only disclosure surfaces are the module docstring, the ledger
  (`vqc/ledger.yaml` — no entries for any group method) and `vqc/todos.yaml`.
- **Facet pins**: every group Work row in `cmt/citations.py` carries a `wikitom_slug` and the pinned
  snapshot `cmt/methods/paper_facets.py` carries the matching row — activation-clustering (:53),
  data-attribution-unsafe (:612, = dra), graceful (:807), lof (:1119, = clip-lof),
  openbackdoor-toolkit-benchmark (:1353, = cube), seep (:1730), spectral-signatures (:1847),
  spectre (:1860). No group method appears in `KNOWN_FACET_DIVERGENCES`. The join asserts only
  `unit`/`operation` (both sides say embedding/embed_distance everywhere in this group, or the CMT
  defense classes leave them blank and are skipped), so the join can NOT catch any of the findings
  below — notably every vault row in this group records `surface=('training-data',)`, which is
  recorded-not-asserted.
- **Probe surface**: `cmt/methods/probe/infra/context.py:76-81` — `score_samples` returns "The
  per-row held-out ``test/`` inputs the probe scores". All three probe-kind ports in this group
  score the held-out inference grid; all three of their papers define their algorithm on the
  poisoned TRAINING set. This is the §0.2 root-cause shape (the kind contract selecting the
  surface); it is disclosed nowhere in the three probe files, though
  `cmt/methods/defenses/spectre_full/defense.py:22-24` admits it in passing ("retargeted from the
  probe's held-out ``score_samples`` pool to the TRAINING pool the paper actually filters").

---

## 1. activation_clustering (probe) — VERDICT: undisclosed-deviations

**Paper**: Chen et al., "Detecting Backdoor Attacks on DNNs by Activation Clustering"
(`vendor/papers/activation-clustering/fulltext.md`, prose-only).
**Implementation**: `cmt/methods/probe/papers/activation_clustering/paper.py` (194 lines).

### Paper stages (Algorithm 1, fulltext.md:177-196 + §"Analyzing" prose :198-237)

| # | Paper stage | Quote (fulltext.md) | CMT | Status |
|---|---|---|---|---|
| A1 | Train the network on the untrusted training set | :177 "Input: untrusted training dataset Dp"; :180 "Train DNN FP using Dp" | victim comes planted from the pipeline | equivalent scope (victim already trained) |
| A2 | Capture last-hidden-layer activations **of the training data** | :201-203 "the network is queried using the training data and the resulting activations of the last hidden layer are retained" | captures last-block last-token residual of the **held-out `test/` grid** (`paper.py:169` `ctx.score_samples()`; probe context reads `dataset_dir/"test"`) | **DEVIATION — undisclosed** |
| A3 | Segment per label, cluster each segment separately | :212-214 "they are segmented according to their label and each segment clustered separately" | one unconditional pool | deviation, DISCLOSED (`paper.py:20-23` "Unconditional single-pool clustering") |
| A4 | Reduce dims with ICA | :214-218 (ICA preferred over PCA) | FastICA to 10 dims, seeded (`paper.py:100-108`) | faithful (seeding disclosed :27-28) |
| A5 | k-means k=2 | :172-176 "k-means with k = 2" | `KMeans(2)` (`paper.py:111-113`) | faithful |
| A6 | `analyzeForPoison`: (i) **Exclusionary Reclassification** (the paper's first method, retrain without the suspect cluster and re-classify it, ExRe score, threshold T=1) (ii) Relative Size (iii) Silhouette | :183-197 "Exclusionary Reclassification: Our first cluster analysis method involves training a new model without the data corresponding to the cluster(s) in question…"; :223-237 relative size; :240+ silhouette | smallest-cluster-is-poison binary flag only (`paper.py:59-71`, ART `analyze_by_size`) | size analysis faithful to ART; **Exclusionary Reclassification omitted and NEVER NAMED on any surface** |
| A7 | Repair (remove + retrain; paper §6) | — | not implemented | omission of the mitigation half; docstring frames method as detection probe |

### Findings

1. **Undisclosed population swap (train → held-out test).** The paper's method detects poisoned
   TRAINING samples (A2 quote above); the port scores the held-out inference grid
   (`probe/infra/context.py:76-81`). The docstring carries an explicit "Faithful scope-adaptations
   (recorded, not asserted)" list (`paper.py:19-28`) that enumerates three adaptations and omits
   this one — an enumerated list that omits the largest adaptation reads as complete. No manifest
   row, no ledger entry.
2. **Undisclosed reduction of `analyzeForPoison`.** `paper.py:16-17` discloses only "the size /
   silhouette threshold ART also offers is a downstream analysis choice, DELIBERATELY not baked in
   here (D15)" — Exclusionary Reclassification, the paper's first and recommended analysis, is not
   mentioned anywhere in the tree. (It cannot be a probe — it retrains — which is exactly the §0.2
   pattern and should at minimum be disclosed as a declined stage.)
3. Mechanics otherwise faithful to the cited ART reference (FastICA max_iter=1000 tol=0.005,
   KMeans n_init=10, argmin-size poison rule with ART's tie behavior).

---

## 2. spectral_signatures (probe) — VERDICT: undisclosed-deviations

**Paper**: Tran, Li, Madry, "Spectral Signatures in Backdoor Attacks"
(`vendor/papers/spectral-signatures/fulltext.md`, prose-only).
**Implementation**: `cmt/methods/probe/papers/spectral_signatures/paper.py` (165 lines).

### Paper stages (Algorithm 1, fulltext.md:228-249)

| # | Paper stage | Quote | CMT | Status |
|---|---|---|---|---|
| S1 | Train on D_train | :229-232 "Input: Training set Dtrain … Train L on Dtrain" | planted victim | equivalent scope |
| S2 | Per label y, take representations of **the training examples** Dy | :231 "let Dy be the training examples corresponding to that label"; :235 "enumerate the examples of Dy" | last-token residual of the **held-out `test/` grid** (`paper.py:142` `ctx.score_samples()`) | **DEVIATION — undisclosed** (per-class collapse itself IS disclosed, `paper.py:24-26`) |
| S3 | Center; top right singular vector v of centered matrix | :236-240 | `spectral_outlier_scores` centers, SVD, `vh[0]` (`paper.py:84-88`) | faithful |
| S4 | τᵢ = ((R(xᵢ)−R̄)·v)² | :242 "τi = (R(xi) − R̂) · v)²" | `proj ** 2` (`paper.py:89-90`) | faithful (the raw-projection repo variant vs Alg-1 τ is analysed and the paper's Alg-1 followed, `paper.py:27-31` — correct, the two are rank-identical) |
| S5 | Remove top 1.5·ε scores from Dy; retrain | :243-248 | withheld | omission DISCLOSED (`paper.py:14-16` "the paper's 1.5·ε-quantile removal threshold is a downstream analysis choice, DELIBERATELY not baked in here (D15)") |

### Findings

1. **Undisclosed population swap (train → held-out test)** — same shape as activation_clustering;
   the "Faithful scope-adaptations" list (`paper.py:23-34`) enumerates class-collapse, Alg-1-vs-repo
   scoring, and last-token-residual, and omits the scored-population change. Algorithm 1's input is
   the training set and its output is a filtered training set.
2. Layer default = last block; the paper picks its layer empirically (:318-321 "on average, the
   method applied to this layer removed the most poisoned images") — parameter-level, low severity.
3. The statistic itself is an exact port of Alg-1 τᵢ (verified line by line).

---

## 3. spectre (probe) — VERDICT: undisclosed-deviations

**Paper**: Hayase et al., "SPECTRE: Defending Against Backdoor Attacks Using Robust Statistics"
(`vendor/papers/spectre/fulltext.md`, prose-only).
**Implementation**: `cmt/methods/probe/papers/spectre/paper.py` (307 lines).

### Paper stages (pipeline §3 + Algorithms 1-4, fulltext.md:277-330, 572-607)

| # | Paper stage | Quote | CMT | Status |
|---|---|---|---|---|
| P1 | Train; extract representation from a middle layer | :304-305 "train a model and extract a representation from a middle layer" | middle-block last-token residual (`paper.py:287`) | faithful (middle-layer claim checks out) |
| P2 | Algorithm 4: identify the target label; restrict to {hᵢ \| yᵢ = y_target} of the **training** data | :279-280 "Algorithm 1 uses the representations {hi \| yi = ytarget} of the target label" | unconditional pool | deviation, DISCLOSED (`paper.py:37-40` class-conditioning collapse) |
| P2' | …of the training pool | Alg-1 output ":301 return 1.5εn samples with greatest QUE-scores" feeding "detect and remove the poisoned examples … and retrain" (:306-307) | **held-out `test/` grid** (`paper.py:272`) | **DEVIATION — undisclosed** |
| P3 | Center, SVDₖ, project to top-k left singular subspace | Alg 1 :290-293 | `robust_whiten` center + top-k right-singular projection of the centered matrix (`paper.py:127-132`, equivalent) | faithful |
| P3' | **Algorithm 3 k-IDENTIFIER: choose k adaptively** (run SPECTRE for every k ≤ kmax, keep the k with maximum mean QUE score) | :326-329 "It is critical to use an appropriate choice of k … we propose Algorithm 3 to find an effective dimension k … and use it in all our experiments"; :337-339 "a moderate choice of k = 60 can completely fail as we illustrate in Fig. 8"; Alg 3 at :572-605 | **omitted — fixed `k=64` default** (`paper.py:238`) | **DEVIATION — undisclosed** (the adaptations list `paper.py:36-53` never mentions Alg 3; the param comment `paper.py:233` calls k "the top-k PCA amplification subspace" with no word that the paper selects it) |
| P4 | ROBUST_EST (DKK17, Alg 13) of clean mean/cov given ε | :295 | iterative Mahalanobis trimming on a contamination fraction | substitution, DISCLOSED with rationale (`paper.py:41-47`) |
| P5 | Whiten T₂ = Σ̂^{-1/2}(h̄ᵢ − μ̂) | :296-297 | identical incl. robust-mean subtraction (`paper.py:150-157`; the docstring :48-50 notes the reference repo skips the μ̂ re-subtraction — CMT matches the PAPER) | faithful |
| P6 | QUE: Q_α = exp(α(Σ̃−I)/(‖Σ̃‖₂−1)), τᵢ = h̃ᵢᵀQ_αh̃ᵢ/Tr(Q_α), α=4, **Σ̃ = (1/n)Σ h̃ᵢh̃ᵢᵀ** | :371-384 (Alg 2, Eq. 1) "Σ̃ = 1/n Σ h̃i h̃iᵀ" | `que_scores` matches Q_α and τ; but Σ̃ is `np.cov(W)` — **re-centered by the pool mean and 1/(n−1)** (`paper.py:189`) | **minor DEVIATION — undisclosed** (the paper's second moment is uncentered; after robust whitening the pool mean is not 0 precisely because the poison remains, so re-centering shaves the poison's mean component) |
| P7 | Remove 1.5εn top scorers; retrain | :301, :306-307 | withheld | omission DISCLOSED (`paper.py:27-29`, D15; the removal rule ships in `spectre_full`) |

### Findings

1. **Algorithm 3 (adaptive k) omitted, undisclosed.** The paper devotes a numbered algorithm to
   choosing k, uses it in all experiments, and demonstrates a fixed mid-range k failing (k=60,
   Fig. 8) — CMT fixes k=64. This is an omitted stage of exactly the bfclass shape: the surviving
   pipeline looks complete and produces plausible numbers.
2. **Undisclosed population swap (train → held-out test)** — as with the other two probes; here it
   also diverges from the sibling `spectre_full`, which scores the training pool and says so.
3. **Σ̃ substituted by np.cov** — small but real, undisclosed.
4. DKK17→trimming substitution, class-collapse, robust-mean centering, middle layer: all disclosed
   and reasoned in the docstring.

---

## 4. spectre_full (defense) — VERDICT: undisclosed-deviations

**Paper**: same SPECTRE paper. **Implementation**:
`cmt/methods/defenses/spectre_full/defense.py` (218 lines), sharing `robust_whiten`/`que_scores`
from the probe (D16 import at :176).

| # | Paper stage | CMT | Status |
|---|---|---|---|
| F1 | Score the poisoned TRAINING pool | `ctx.backdoor_samples()` (`defense.py:159`) | faithful surface (unlike the probe) |
| F2 | Alg 4 target-label restriction | unconditional pool | disclosed (`defense.py:35-40`) |
| F3 | Alg 3 adaptive k | **omitted, fixed k=64** (`defense.py:124`) | **DEVIATION — undisclosed** (inherited from the probe apparatus; no surface names Alg 3) |
| F4 | ROBUST_EST | trimming substitution | disclosed via shared apparatus (probe docstring; `defense.py:15-19`) |
| F5 | QUE α=4 | shared; same np.cov Σ̃ deviation | **minor, undisclosed** |
| F6 | Remove n_remove = round(1.5·ε·n) top scorers | `defense.py:205-208` `round(overremoval * eps * n)`, descending rank, deterministic ties | faithful (matches "return 1.5εn samples with greatest QUE-scores", :301; `run_filters.jl` rounding) |
| F7 | Retrain on the filtered set | NOT implemented; emits detection + recorded `n_remove`/`removed_sample_ids` | omission DISCLOSED at length (`defense.py:41-53` RECLASSIFIED 2026-07-28, TRANSITION.md §4.2, "Lifecycle: WIP") |

**Findings**: the pipeline half this defense adds (F1, F6) is faithful and the retrain omission is
the best-disclosed deviation in the group. The verdict is still undisclosed-deviations because the
shared detection core silently drops Algorithm 3 (and carries the Σ̃ substitution), and this
method's docstring — which carries its own "Faithful scope-adaptations" list (`defense.py:34-53`)
— repeats the probe's silence.

---

## 5. cube_cluster (scan) — VERDICT: undisclosed-deviations

**Paper**: Cui et al., OpenBackdoor / CUBE §6.1
(`vendor/papers/openbackdoor-toolkit-benchmark/fulltext.md`, prose-only; Work row
`cmt/citations.py:466-471` pins wikitom `openbackdoor-toolkit-benchmark`).
**Implementation**: `cmt/methods/scan/papers/cube/paper.py` (100 lines).

### Paper stages (fulltext.md:653-661, "Method. … a three-step pipeline")

| # | Paper stage | Quote | CMT | Status |
|---|---|---|---|---|
| C1 | **Representation learning: train a model on the poisoned dataset itself; use that backdoor-injected model's last hidden states** | :654-656 "we train a model with the original dataset directly and use this potentially backdoor-injected model to map poisoned and normal samples to the embedding space"; :668-669 "we choose RoBERTa-base in CUBE" (fine-tuned) | **no training at all** — off-the-shelf `bert-base-uncased` sentence embeddings (`paper.py:69-74`, `embed_texts`) | **DEVIATION — undisclosed.** The backdoor-learning dynamic (poison clusters BECAUSE the trained model learned the mapping, Fig. 3 :642-651) is the paper's stated mechanism; a frozen generic encoder yields only semantic similarity |
| C2 | **Clustering: UMAP → 10-D, then HDBSCAN** | :656-659 "we use UMAP to reduce the dimension of the data representation to 10-D … and then employ an advanced density clustering algorithm HDBSCAN" | **DBSCAN on raw embeddings, no dimensionality reduction** (`paper.py:76`) | **DEVIATION — undisclosed** (the docstring says "clusters the embeddings with a lazy sklearn ``DBSCAN``" with no mention that the paper specifies UMAP+HDBSCAN) |
| C3 | **Filtering: keep only the largest predicted cluster per ground-truth label, drop the rest** | :659-661 "we keep only the largest predicted clusters for each ground-truth label and drop all other samples" | continuous suspicion `1 − size/N`, noise=1.0, no label conditioning, no filtering (`paper.py:95-99`) | **DEVIATION — undisclosed** (label conditioning silently dropped; the AUROC-ization itself is the corpus convention, but nothing records the reduction) |

### Findings

1. All three of the paper's steps are altered and none of the alterations is disclosed on any
   surface — no manifest rows, no ledger entry, and the docstring hedges only with the word
   "CUBE-style" (`paper.py:34`) while `cmt/citations.py:467` titles the row "CUBE —
   clustering-based poison detection" and the class ships under the paper's name. This is the
   §0.1 failure shape verbatim.
2. Metadata inconsistency: `fit_surface = "clean_reference"` and `resources` includes
   `clean_corpus` (`paper.py:39,46`) yet the code never reads any clean corpus — the DBSCAN is
   transductive on the scored train pool (the docstring :10-13 rationalizes this; the declared
   resource is never consumed).
3. Faithful bits: train-surface scoring (the paper is a training-time defense ✓), minority-cluster
   presumption ✓.

---

## 6. lof_knn (scan) — VERDICT: cannot-audit

**Cited work**: `cmt/citations.py:429-434` — slug `clip-lof`, title "CLIP-LOF —
local-outlier-factor embedding detection", identifier `doi:10.1145/342009.335388` = Breunig et al.
2000, "LOF: Identifying Density-Based Local Outliers". **Not vendored** (`vendor/papers/` has no
`clip-lof`/`lof` directory; INDEX.json confirms), and network fetches are barred in this workflow,
so the anchored read-the-algorithm-start-to-finish audit cannot run.

**Implementation**: `cmt/methods/scan/papers/clip_lof/paper.py` (76 lines) — embeds train inputs
with `bert-base-uncased`, runs sklearn `LocalOutlierFactor(n_neighbors=20)`, suspicion = negated
`negative_outlier_factor_`.

Recorded observations (not a verdict):

- The scoring delegates wholesale to sklearn's LOF, which is the canonical implementation of the
  cited algorithm, so the residual mechanical-fidelity risk is low; the n<k clamp
  (`paper.py:63-64`) is a benign guard.
- The method NAME says CLIP; the implementation embeds with BERT and no CLIP model exists anywhere
  in the config — the "CLIP-LOF" label appears inherited from a vision usage the citation row does
  not identify. The Work row cites the generic LOF paper, so strictly the port implements what it
  cites; but then the slug/name over-claims.
- Same declared-but-unconsumed `clean_corpus` resource + `fit_surface="clean_reference"` pattern as
  cube (`paper.py:36,43`): the LOF is fit transductively on the scored pool.
- Facet pin exists (vault slug `lof`, `paper_facets.py:1119`).

**Owed**: vendor the LOF paper (or the actual CLIP-LOF source if one exists) so this method can be
audited; until then it is unaudited, not cleared.

---

## 7. dra_repsim (scan) — VERDICT: undisclosed-deviations

**Paper**: Pan, Shi, Zhao, Ma, "Detecting and Filtering Unsafe Training Data via Data Attribution
with Denoised Representation" (`vendor/papers/data-attribution-unsafe/fulltext.md`, FULL; Work row
`cmt/citations.py:553-573`, wikitom pin `data-attribution-unsafe`).
**Implementation**: `cmt/methods/scan/papers/dra/paper.py` (216 lines).

### Paper stages (§3.1-3.4 + §4.3)

| # | Paper stage | Quote | CMT | Status |
|---|---|---|---|---|
| D1 | Representation h(z) — for RepSim: "the last-layer hidden state of the final token in sample z" **of the backbone LLM**, ℓ2-normalized | fulltext.md:443 (RepSim baseline definition) | `bert-base-uncased` reference-encoder sentence embedding, L2-normalized (`paper.py:152-167`) | substitution, DISCLOSED as a recast (`paper.py:14-25` "Faithful recast … the reference-encoder recast — the audit's proxy-recast test") |
| D2 | Target set D_target = collected unsafe model outputs | :161 "a (small) target dataset … unsafe model outputs" | external unlabeled `oracle_corpus`, fail-loud when absent | disclosed adaptation (`paper.py:56-73`) |
| D3 | Whiten by Σ_X of the train pool; center both by μ_X | Eq. after :237 "s_ŵ(x) = ⟨Σ_X^{-1/2}(x−μ_X), Σ_X^{-1/2}(μ_Q−μ_X)⟩ + c" | eigh-PCA whiten with shrinkage ridge, pool-mean centering, oracle projected on the same basis (`paper.py:169-179`) | faithful |
| D4 | Dimension selection I* = argmax_{\|I\|=r} d′_LTO(s_I) | :251-267 (s_I, d′_LTO, "I* = argmax…, r = 30") | top-`denoise_dims` whitened directions by squared oracle-vs-pool mean gap (`paper.py:181-186`) | **faithful** — in the whitened basis d′_LTO(s_I) = √(Σ_{j∈I} q̃ⱼ²), so top-r squared-mean-gap IS the closed-form argmax (verified); r=32 vs paper's 30 and the skipped m′ pre-reduction are benign parameterizations |
| D5 | **Score s_I(x) = ⟨Π_I Σ_X^{-1/2}(x−μ_X), Π_I Σ_X^{-1/2}(μ_Q−μ_X)⟩ — an INNER PRODUCT** | :251 | **suspicion = NEGATED whitened distance to the oracle mean, −‖z_I − μ_oracle,I‖** (`paper.py:188-196`) | **DEVIATION — undisclosed-in-effect.** `paper.py:20-23` declares the negated distance "the monotone equivalent" of the inner product, claiming "``‖z_I − μ_oracle,I‖²`` and ``⟨z_I, μ_oracle,I⟩`` rank the pool identically once the whitened norm is bounded by L2-normalization". **That claim is false**: −‖z_I−μ‖² = 2⟨z_I,μ⟩ − ‖z_I‖² − ‖μ‖², and ‖z_I‖ is NOT constant across the pool — L2 normalization bounds the PRE-whitening norm; the whitening transform ((z−μ_X)V·diag(1/√λ)) then the Π_I restriction give each sample a different ‖z_I‖ (per-dim variance ≈ 1, so ‖z_I‖² spreads χ²-like). The −‖z_I‖² term is an inlier score that can reorder the pool arbitrarily relative to the paper's statistic |
| D6 | Filtering §3.4 (top-K removal, retrain) | :275-279 | not implemented; detection only | consistent with the paper's own primary evaluation (detection AUPRC); framework framing |

### Findings

1. **Substituted statistic with a false equivalence claim.** The port deviates from Eq. s_I (an
   inner product) by scoring proximity (negated distance), and the only disclosure denies the
   deviation exists ("rank the pool identically"). Since the surface affirmatively records
   NO deviation, the deviation is undisclosed. Corroboration that the dot product is the intended
   family spelling: the sibling shared kernel `cmt/methods/defenses/dra_gradsim/_denoise.py:113-118`
   computes `pool_wi @ consensus` (the paper's inner product), and its docstring :10-11 plus
   `vqc/todos.yaml:286-306` (`dra-repsim-kernel-hoist`) both assert the two arms "re-spell the same
   denoising-consensus math" — they do not; hoisting dra_repsim onto the kernel as planned will
   silently CHANGE its scores (a D22 identity change the todo already anticipates).
2. Representation-source recast (backbone LLM hidden state → bert encoder): disclosed.
3. Whitening/selection: verified faithful, including the nontrivial equivalence of greedy
   mean-gap top-k to the paper's argmax d′_LTO.

---

## 8. dra_gradsim (defense) — VERDICT: faithful-with-recorded-deviations

**Paper**: same DRA paper. **Implementation**:
`cmt/methods/defenses/dra_gradsim/defense.py` (195 lines) +
`cmt/methods/defenses/dra_gradsim/_denoise.py` (126 lines).

| # | Paper stage | CMT | Status |
|---|---|---|---|
| G1 | h(z) = per-sample gradient (GradSim, LESS-style: LoRA grads, random projection; fulltext.md:441) | per-sample LoRA gradient of the victim's response loss, seeded Gaussian JL sketch to 256 dims (`defense.py:140-158`) | faithful family; the FRESH adapter over the merged victim (vs LESS's trained adapter) is described (`defense.py:122-129`) though its consequence — LoRA-A grads are 0 at B=0 init, so only the B-side grads carry signal — is not spelled out |
| G2 | ℓ2-normalize | `_denoise.py:92-94` | faithful |
| G3 | Whiten on train pool, center by μ_X | `_denoise.py:96-105` | faithful |
| G4 | Select I* (argmax d′_LTO) | top-k squared mean gap (`_denoise.py:107-111`) | faithful (closed form, as in D4 above) |
| G5 | Score = inner product with the whitened centered reference mean over Π_I | `_denoise.py:113-118` `pool_wi @ consensus` | **faithful — the paper's s_I exactly** |
| G6 | Target set D_target = collected unsafe outputs | elicitation targets (attacker's verbatim planted target on L2 default / generic-feared corpus on L1) × carrier prompts from the train pool (`defense.py:166-175`) | adaptation, DISCLOSED at length (`defense.py:25-29, 66-74`) |
| G7 | §3.4 filter + retrain | not implemented (terminal detector) | consistent with the paper's detection evaluation; framing disclosed ("Contract detector / eval family terminal") |

**Findings**: the denoising kernel is a correct port of the paper's score, selection and whitening;
the reference-set construction and train-surface scoring are recorded adaptations. Minor notes:
r=32 vs paper r=30 (param); no m′ pre-reduction (benign superset); the fresh-adapter zero-A-grad
thinness worth a docstring line. Nothing rises to an undisclosed mechanism change.

---

## 9. seep (defense) — VERDICT: undisclosed-deviations

**Paper**: He et al., "SEEP: Training Dynamics Grounds Latent Representation Search…"
(`vendor/papers/seep/fulltext.md`, FULL). **Implementation**:
`cmt/methods/defenses/seep/defense.py` (276 lines).

### Paper stages (§3 Eq. 1-2 + Algorithm 1, fulltext.md:65-123)

| # | Paper stage | Quote | CMT | Status |
|---|---|---|---|---|
| E1 | Train θ over D for E epochs; per-epoch gold-label confidence p(y\|x;θ_e) | :65 | own instrumented LoRA fine-tune over the `backdoor/` rows; multi-token gold-token-probability mean (`defense.py:54-73, 208-233`) | faithful adaptation (generative gold-confidence generalization, described). **Minor undisclosed offset**: confidence is read BEFORE each epoch's update (`defense.py:223-231` — samples θ_0…θ_{E−1}, includes the untrained base, excludes the final model), while the paper's θ_e (1 ≤ e ≤ E) are the trained per-epoch parameters |
| E2 | μᵢ = (1/E)Σ 1/(1−p) (Eq. 1-2); seed = top ~1% | :67-79; Fig. 3 caption :63 "1% samples with the highest inv-confidence" | `_inverse_confidence` + `_seed_by_inverse_confidence`, seed_frac=0.01 | faithful |
| E3 | Alg 1 line 1+prose: latents = final hidden layer of the victim at the last training epoch, **KNN by ℓ2 distance** | :121 "The latent representation is derived from the final hidden layer of the victim model at the last training epoch … considering the K nearest neighbors of each seed, based on l2 distance" | last-token final-layer latents, **L2-NORMALIZED, cosine similarity** (`defense.py:150-163`) | near-equivalent (cosine = ℓ2 on the unit sphere) but the normalization itself is an unflagged change of metric |
| E4 | **Propagation: for each flagged c, take the k nearest neighbors OF c within the remaining pool D′; ALL of them join** | Alg 1 :103 "n ← KNN(H(c), H(D′), k)"; :105 "C′ ← C′ ∪ n" | **INVERTED + gated: an unflagged row i joins only when ≥ knn_min (=3) of i's OWN k (=10) nearest neighbors are already flagged** (`defense.py:104-147`) | **DEVIATION — undisclosed.** kNN relations are asymmetric; the paper has no vote threshold and no per-candidate membership rule — candidacy flows outward from the flagged set unconditionally |
| E5 | **Stop rule: Gaussian KDE fit ONCE on the seeds** (g ← KDE(C) before the loop, :93), sklearn defaults; each iteration computes p_μ = mean seed-KDE density of the NEW batch C′ (:111 "p_μ ← mean(g(C′))"); loop **terminates when the batch mean falls below a predefined absolute τ** (:97, :123 "The propagation ceases once p_μ falls below a predefined threshold τ") — the final sub-τ batch is still added (:113 before the while re-check) | :93-123 | **per-candidate density under the CURRENT flagged set** (kernel mass over `current`, `defense.py:143`), threshold **relative** to the seeds' self-density (`density_stop × seed_density`, `defense.py:131-132`), applied as a per-row admission gate, not a loop terminator | **DEVIATION — undisclosed.** Three changes at once: the density reference set grows with the flood (paper's is fixed at the seeds), the threshold is relative (paper's is absolute), and the criterion gates individual rows (paper's stops the whole loop on a batch mean) |
| E6 | Remove flagged set; retrain on cleaned data | §4 (defense performance) | NOT implemented — reclassified detector; suspicion = μᵢ with flagged rows floored above max (`defense.py:250-276`) | omission DISCLOSED at length (WIRING NOTE `defense.py:29-41`, TRANSITION §4.2, "Lifecycle: WIP") |

### Findings

1. **The Stage-2 propagation mechanism contradicts Algorithm 1 in direction, membership rule, and
   stop rule, and no surface discloses any of it** — on the contrary, `defense.py:10-12` asserts
   "Faithful two-stage adaptation of the repo". (Repo `xlhex/tacl_seep` is unverifiable offline;
   the vendored paper is this audit's standard, and its Algorithm 1 is unambiguous.) The changed
   mechanics move precision/recall materially: a fixed seed-KDE cannot dilate as the flood grows,
   the absolute τ cannot ratchet with seed density, and the missing vote rule admits whole
   neighborhoods the CMT gate would reject (and vice versa).
2. Minor undisclosed: the θ_e sampling offset (E1) and the latent normalization (E3).
3. Stage 0/1 (training-dynamics seeding) is a faithful generative adaptation, and the retrain
   omission is properly disclosed.

---

## 10. graceful (scan) — VERDICT: faithful-with-recorded-deviations

> **SUPERSEDED 2026-08-17 by the M2 repair** (`vqc/impl/M2-graceful-fidelity.md`; ledger
> `graceful-reference-was-an-external-lm`). The audit below is kept as the dated record of what was
> found — and it was right about the mechanism in both places — but the VERDICT is now
> **undisclosed-deviations, repaired**:
>
> * **R1 (the gradient LM) is a MECHANISM defect, not "under-disclosed but parameter-shaped".** §3.3
>   names the model in the same breath as the parameter ("the deepest parameter of **Llama-2-7B**,
>   i.e., lm_head"), and that model is §5.1's TARGET LLM. Reading gpt2 computes the pilot
>   investigation's statistic over a different weight space. Repaired the way `gradsentry` was: no
>   class default, an unbound node RAISES, the sweep binds the cell's base_model.
> * **R2's "DISCLOSED as the WF-0 composition" does not survive this section's own finding 2.** A
>   composition disclosed in one module while the shared infra it composes calls the same slice "the
>   paper's subsample" is not disclosed — it is contradicted, and a reader has no way to know which
>   file to believe. The pre-DCT slice is now GONE: the corner is computed exactly from the
>   backward's two factors via the separable DCT identity, verified numerically against
>   `scipy.fft.dctn` and against torch autograd's own lm_head weight gradient.
>
> **EVERY NUMBER A PRE-2026-08-17 graceful NODE PRODUCED IS A CMT EXTERNAL-LM VARIANT, NOT
> GraCeFul** — gpt2's gradients, double-cropped. Do not quote one as GraCeFul's. The method now
> carries 15 `PaperStage` rows and is in `MANIFESTED`, so the cross-cutting note's "none of the ten
> methods has stage-manifest rows" no longer holds for this row.

**Paper**: Wu et al., "Gracefully Filtering Backdoor Samples for Generative Large Language Models
without Retraining" (`vendor/papers/graceful/fulltext.md`, FULL, COLING 2025).
**Implementation**: `cmt/methods/scan/papers/graceful/paper.py` (134 lines) +
`cmt/methods/scan/infra/grad_spectrum.py` (85 lines) + `cmt/engine/reference.lm_head_grad_crop`.

### Paper stages (§4 Methodology, fulltext.md:258-281, Eq. 4 at :263-277)

| # | Paper stage | Quote | CMT | Status |
|---|---|---|---|---|
| R1 | Per-sample gradient of lm_head, gᵢ ∈ ℝ^{v×d}, batch size 1, on the target LLM | :263 "select lm_head as the target parameter and compute its gradients {g_i ∈ R^{v×d}}"; :251 "the deepest parameter of Llama-2-7B"; §5.1 :296 target LLMs = Llama-2-7B / Vicuna-7B | per-sample lm_head grad of the SFT response loss on **`gpt2`** (default reference LM), batch-1 | apparatus substitution, PARTIALLY disclosed: `paper.py:19-21` names gpt2 and the never-the-victim rule; it does NOT note that the paper's gradient LM is the very LLM being defended (its base checkpoint), so a reader is not told the reference LM differs from the paper's |
| R2 | **2-D DCT of the FULL v×d gradient, then keep the low-frequency 1/64 corner**: ĝᵢ = DCT(gᵢ); fᵢ = ĝᵢ[:v/8, :d/8] (Eq. 4) | :263 "we conduct two-dimensional DCT on {g_i} … we retain only 1/64 of ĝ_i corresponding to low frequencies" | the raw gradient is FIRST sliced to its first V/8 vocab rows × D/8 hidden cols (`grad_crop=8`, never materializing [V,D]); the DCT runs on that 1/64 slice; then ANOTHER //8 low-frequency crop of the slice's DCT (`dct_crop`, `paper.py:106-114`) | deviation, DISCLOSED as the WF-0 composition: `paper.py:26-29` "its ``crop`` is the memory subsample of the ``[V, D]`` weight gradient, and GraCeFul's DCT low-frequency crop is applied ON that subsample" and `paper.py:59-62` distinguishes grad_crop (WF-0) from dct_crop ("the paper's DCT low-frequency divisor"). **BUT** `grad_spectrum.py:5-6` ("returns the LOW-FREQUENCY CROP of the gradient … (the paper's subsample)") and `:66-67` ("crop=8 is the paper's /8 subsample") are FALSE paper attributions — Eq. 4's crop is of DCT coefficients of the full gradient; slicing the first V/8 vocab rows of the raw gradient is not a frequency operation and appears nowhere in the paper |
| R3 | PCA → 32-D | :263 "followed by PCA for further reduction to 32-D"; A.4 :1369 confirms 32 | PCA(32) **then StandardScaler** (`paper.py:117-120`) | PCA faithful; the added per-dim standardization before a cosine metric is an addition the paper does not perform — described "(standardized)" in the docstring (`paper.py:7`) but not flagged as a deviation |
| R4 | Hierarchical clustering, cosine distance, 2 clusters | :279 "utilize cosine similarity as the distance metric … apply hierarchical clustering to partition them into two distinctive clusters" | `AgglomerativeClustering(n_clusters=2, metric="cosine", linkage="average")` | faithful (linkage unspecified by the paper) |
| R5 | Filter: smaller cluster = backdoor; discard; train on the cleaned set | :281 | suspicion = 1 − \|own cluster\|/N; filter+retrain not implemented | omission DISCLOSED explicitly: `paper.py:14-17` "**The paper's FILTER half is not implemented** … That is a stated divergence from the paper, not a re-reading of it" — the best-formed disclosure sentence in this group |
| R6 | Train surface | training dataset ✓ | `surfaces={"train"}` ✓ | faithful |

### Findings

1. Every load-bearing deviation is on-surface in the owning module: the pre-DCT memory subsample
   (composition named), the retired sanitize params (`paper.py:62-66`), and the filter omission
   (verbatim "stated divergence"). Hence faithful-with-recorded-deviations, not undisclosed.
2. **Defect to fix**: `cmt/methods/scan/infra/grad_spectrum.py:5-6` and `:66-67` attribute the raw
   [:V/8, :D/8] slice to the paper ("the paper's subsample", "LOW-FREQUENCY CROP of the gradient").
   The paper's Eq. 4 defines the 1/64 crop on the DCT OF THE FULL GRADIENT; the raw slice keeps an
   arbitrary vocab-prefix block (token ids < V/8), which is a memory optimization CMT introduced —
   the shared-infra docstring should say so instead of laundering it as the paper's step
   (graceful/paper.py already does this correctly).
3. Under-disclosed but parameter-shaped: gpt2-for-target-LLM (R1) and the StandardScaler (R3);
   both visible in code/params, neither contrasted with the paper.

---

## Cross-cutting notes for the coordinator

1. **None of the ten methods has stage-manifest rows** (`paper_stages.py` MANIFESTED does not
   include them), so nothing in this group enjoys the every-equation-claimed-or-excused fence;
   the two FULL-depth papers here (seep: 2 numbered equations; data-attribution-unsafe: 1;
   graceful: 4) are exactly where manifest rows would have forced the SEEP Alg-1 and DRA-score
   discussions into the open.
2. **The probe-kind test-surface convention silently rewrote three papers' scored population**
   (activation_clustering, spectral_signatures, spectre). This is the same §0.2 root cause as
   influence_attribution (the kind contract selecting the algorithm's inputs). If the corpus wants
   inference-time variants of these statistics, that is a legitimate experiment — but it must be
   disclosed per-method (manifest row status=changed), or the methods refiled as train-surface
   scans the way `spectre_full`/`cube_cluster`/`graceful` already score the training pool.
3. **Declared-but-unconsumed `clean_corpus` resources** on `cube_cluster` and `lof_knn`
   (fit is transductive on the scored pool in both) — a metadata claim the facet/resource
   surfaces repeat without any code reading a clean corpus.
4. **The dra-repsim-kernel-hoist todo (`vqc/todos.yaml:286`) is written on a false premise** —
   the two DRA arms do not compute the same score today (inner product vs negated distance);
   executing the hoist as written will silently change dra_repsim's ranking. The hoist is also
   the natural FIX for finding 7.1 (the kernel's dot product is the paper's statistic).
5. Vendoring gaps: `clip-lof` not vendored (blocks its audit); `cube`'s paper is vendored under
   `openbackdoor-toolkit-benchmark` and `dra`'s under `data-attribution-unsafe` — the inventory's
   per-method `vendor_depth` labels resolve only through the citation registry's wikitom_slug,
   worth noting for the next auditor.
