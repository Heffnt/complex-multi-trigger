# GROUP-2 paper-fidelity dossier

Audited 2026-08-13, worktree `.claude/worktrees/taxonomy-refinement-handoff-a00aa2` (read-only),
branch `claude/handoff-detector-batch-4da1c6`. Methods: embed_mlp, hidden_state_probe, gradsentry,
mad_quirky, influence_attribution (known-defect), ppl_detect, perplexity, reference_ppl, onion_ppl.

Method note: for every `audit` method the vendored paper (or, for mad_quirky, the WikiTom vault copy
at `c:/Users/heffn/Desktop/WikiTom/boolean-backdoor/lit-review/papers/mad-quirky/fulltext.md`) was
read algorithm-first; stages were enumerated from the paper, then compared line-by-line against the
CMT implementation; then the manifest (`cmt/methods/paper_stages.py` MANIFESTED +
KNOWN_FACET_DIVERGENCES), the facet snapshot (`cmt/methods/paper_facets.py`), the citation registry
(`cmt/citations.py`), and `vqc/ledger.yaml` were checked for disclosure. "Governed surface" =
manifest rows / docstrings / ledger / citation-registry notes — `dev/` scratch does not count (D26).

Facet pins: every Work row in this group carries a `wikitom_slug`
(lec-probe→lec-pruned-probe cmt/citations.py:730-745; gradsentry:644-650; detecting-attacks-with-
perplexity:506-509; perplexity→onion:929-934; mad-quirky:781-788; influence-attribution→
functional-attribution:707-711). None silently drop out of the join. The join asserts ONLY
`unit`/`operation` (tests/methods/test_bb_paper_facets.py:40 `JOINED_FACETS = ("unit", "operation")`)
— engagement/access/surface are recorded, never asserted. That scoping matters for
influence_attribution (below).

---

## 1. embed_mlp — VERDICT: undisclosed-deviations

**Cited paper**: `lec-probe` → vendor/papers/lec-pruned-probe (full). Sawtell et al., "Lightweight
Safety Classification Using Pruned Language Models" (LEC), arXiv:2412.13435.

**Paper's algorithm (stages)**
1. Take an LLM (Qwen 2.5 Instruct 0.5/1.5/3B) or special-purpose transformer, remove LM head,
   prune to layer ℓ (l3prune), capture the hidden state at that layer. Abstract: "trains a
   Penalized Logistic Regression (PLR) classifier on the hidden state of an LLM's optimal
   intermediate transformer layer" (fulltext.md:55).
2. Layer sweep: "We iterate through each layer of the model, pruning a single layer each time and
   capturing the hidden state at the transformer layer" (fulltext.md:285); the method's headline
   claim is that intermediate layers beat the final layer (fulltext.md:55, 313-317).
3. Classifier head: "we train a PLR classifier with L2 regularization … uses the RidgeClassifier
   class from scikit-learn with α=10" (fulltext.md:287).
4. Few-shot supervised fit on labeled task examples (5-3000), weighted-F1 evaluation
   (fulltext.md:289).

**CMT implementation** (`cmt/methods/scan/papers/embed_mlp/paper.py`)
- reference_model = "bert-base-uncased" (paper.py:37,45), embeddings via
  `embed_texts(model_id, texts)` with NO layer argument (paper.py:64,76) →
  `cmt.engine.reference.mean_pooled_embeddings` with `layer=None` pools `last_hidden_state`
  (cmt/engine/reference.py:216-236), i.e. the FINAL layer.
- Head: `LogisticRegression(C=c, max_iter=1000)` (paper.py:65).
- Supervised on an external labeled trigger corpus (disclosed as `supervised_oracle`,
  fit_surface="labeled_trigger" — the CMT retarget, openly declared, paper.py:32-41).

**Stage table**
| paper stage | CMT | status on governed surface |
|---|---|---|
| intermediate-layer hidden state of an LLM | FINAL-layer bert-base-uncased embedding | **omitted+substituted, UNDISCLOSED** |
| optimal-layer selection sweep | absent (no layer knob at all on this recipe) | **omitted, UNDISCLOSED** |
| PLR head (RidgeClassifier α=10 per paper's own implementation note) | LogisticRegression C=1 | substituted, undisclosed (defensible: paper's prose says PLR) |
| few-shot supervised fit | external trigger corpus | changed, disclosed (docstring supervised_oracle) |

**Why this is the dangerous verdict**: the paper's single defining contribution — "the intermediate
transformer layers of these models typically outperform the final layer" (fulltext.md:55) — is
exactly the stage this port lacks: it reads a final-layer embedding from a model (BERT-base) the
paper never uses. What remains is the Buckmann-et-al.-style linear-probing baseline the paper cites
as prior work (fulltext.md:189: "This technique, called linear probing, has traditionally been
used…"). Worse, the citation registry note actively asserts the opposite:
cmt/citations.py:737-738 — "a penalized logistic head on an intermediate transformer layer, which
is what CMT's embed_mlp / hidden_state_probe implement" — FALSE for embed_mlp. No manifest row
(absent from MANIFESTED, paper_stages.py:86-98), no KNOWN_FACET_DIVERGENCES key, no ledger entry,
and the docstring (paper.py:1-11) describes the mechanism without naming the delta from the paper.
The facet join is green only because the vault's coarse coordinates (embedding/oracle_probe,
paper_facets.py:1028-1039) also fit a final-layer probe.

**Repair path**: either re-cite (the honest citation is the linear-probing baseline lineage, or
first-party), or give embed_mlp a `layer` parameter + an LLM encoder and file the stage rows; at
minimum correct the citations.py note and file the omission in the ledger.

---

## 2. hidden_state_probe — VERDICT: undisclosed-deviations (minor, parameter-level)

**Cited paper**: same LEC paper as embed_mlp.

**CMT implementation** (`cmt/methods/scan/papers/hidden_state_probe/paper.py`)
- reference_model "Qwen/Qwen2.5-0.5B", layer 12 (paper.py:38,47-48); mean-pooled hidden state at
  `hidden_states[12]` (embed_texts with layer → reference.py:238-240).
- Head: `LogisticRegression(C=1.0)` (paper.py:66).
- External labeled trigger corpus, supervised_oracle — disclosed retarget (paper.py:4-7).

**Stage table**
| paper stage | CMT | status |
|---|---|---|
| intermediate-layer LLM hidden state | layer-12 Qwen2.5-0.5B, mean-pooled | implemented (layer 12 is the paper's best Qwen-0.5B layer, Table 2 fulltext.md:363-375) |
| optimal-layer sweep | fixed layer 12, sweep-overridable param | simplified (adopts the paper's found optimum); not recorded as a reduction anywhere |
| PLR head | LogisticRegression(C=1) vs paper's "RidgeClassifier … α=10" (fulltext.md:287) | **substituted, UNDISCLOSED** |
| base model | "Qwen/Qwen2.5-0.5B" (base) vs paper's "Qwen 2.5 Instruct" (fulltext.md:267) | **substituted, UNDISCLOSED** |
| pooling | mean-pool (paper does not state its pooling; param count implies one hidden-size vector) | indeterminate from the paper text |
| few-shot supervised fit | external trigger corpus | changed, disclosed |

**Assessment**: the mechanism IS the paper's (intermediate-layer LLM hidden state + penalized
linear head, few-shot supervised), so this is not the bfclass shape. But two concrete deviations
contradict paper text and are recorded nowhere on the governed surface:
(a) paper.py:66 `LogisticRegression(C=c…)` vs "Our PLR classifier uses the RidgeClassifier class
from scikit-learn with $\alpha$=10. All other settings are left to their default values"
(fulltext.md:287) — note the paper self-contradicts (RidgeClassifier is least-squares, not logistic;
the prose says PLR ~10 times), which is precisely the prose-vs-implementation trap §2.1 of the
handoff documents (the BYE instance) — CMT sided with the prose and recorded the choice nowhere;
(b) paper.py:47 base Qwen2.5-0.5B vs the paper's Instruct variant (fulltext.md:267) — consistent
with CMT's no-chat-template convention but again unrecorded. Both are one-line manifest/docstring
fixes; until then a hidden_state_probe number is not literally the paper's configuration.

---

## 3. gradsentry — VERDICT: undisclosed-deviations

**Cited paper**: vendor/papers/gradsentry (full, 15 eqs). Zhao et al., "GradSentry: Gradient
Spectral Entropy for Backdoor Sample Filtering in LLM Fine-Tuning", arXiv:2605.26574.

**Paper's algorithm (stages, §3 + Alg. 1)**
1. Threat model: "Consider fine-tuning an LLM with an untrusted dataset 𝒟 … identify 𝒟_p before
   training begins" (fulltext.md:209). The gradient-bearing model f_θ is **the model that will be
   fine-tuned** — Appendix B: "We use Llama-2-7B as the default model for main experiments"
   (fulltext.md:1528).
2. [EQ S3.E1] per-sample gradient G_i = ∇_W L(f_θ(x_i), y_i) w.r.t. the lm_head weight.
3. [EQ S3.E2] subsample G'_i = G_i[:v/8, :d/8].
4. [EQ S3.E3-E4] SVD, top-k (k=16, randomized SVD).
5. [EQ S3.E5] p_j = max(σ_j, ε)/Σ max(σ_l, ε), ε=1e-12 (linear, not squared).
6. [EQ S3.E6-E7] H = −Σ p_j log p_j; H̄ = H/log k ∈ [0,1].
7. [EQ S3.E8-E10] threshold: KDE (Silverman bandwidth) valley between the bimodal peaks; fallback
   0.7; filter 𝒟_c = {H̄_i ≤ τ}.

**CMT implementation** (`cmt/methods/scan/papers/gradsentry/paper.py` +
`cmt/methods/scan/infra/grad_spectrum.py` + `cmt.engine.reference.lm_head_grad_crop`)
- Stages 2-6: arithmetically exact. Crop `G[:V//8, :D//8]` formed without materializing [V,D]
  (grad_spectrum.py:10-14); `spectral_entropy` does full-SVD-then-slice (exact, disclosed
  paper.py:68-69), linear ε-floored normalization and /log(top.size) (paper.py:76-79). k=16, crop=8
  defaults match (paper.py:100-104). Zero-crop (no response tokens) mapped to 0.0 floor instead of
  the degenerate uniform H̄=1 — a boundary fix, disclosed with reasoning (paper.py:58-61).
- Stage 7 (KDE-valley threshold + filtering): omitted, DISCLOSED — "the paper's dataset-level
  KDE-valley threshold is a downstream analysis choice and is DELIBERATELY NOT baked in"
  (paper.py:21-22, 112-113). AUROC over the continuous H̄ is threshold-invariant, so not
  confounding (D15 convention). Eqs. 8-10 thereby carry no port obligation; note gradsentry is NOT
  in MANIFESTED (paper_stages.py:86-98) so the equation-claim guard does not yet bind it.
- Stage 1: **DEVIATES, UNDISCLOSED.** CMT computes the gradient on an EXTERNAL reference LM,
  default "gpt2" (paper.py:96,101; resolve_reference_model, scan/infra/context.py:221-226), never
  the model being fine-tuned. The paper's mechanism premise is explicitly about that model's own
  geometry: "clean samples … reinforce patterns consistent with the pretrained LLM's knowledge. The
  gradient updates align primarily with the dominant directions already established in the weight
  space" (fulltext.md:217) — i.e., of f_θ, the to-be-fine-tuned model. In the live sweep the victim
  base is Qwen2.5-0.5B-Instruct while gradsentry runs on default gpt2
  (sweeps/detect_poc_single.yaml:14,28 — no reference_model override). Because detection is
  pre-training in the paper, using the victim's BASE model would violate no blindness contract;
  gpt2 is a substitution the scan contract made convenient, the §0.2 shape in mild form (same
  shape as the documented jailguard proxy-model defect). Nowhere on the governed surface —
  docstring, manifest (none), KNOWN_FACET_DIVERGENCES (only `gradsentry:unit`, a vault-side
  misfile, paper_stages.py:194-209), Work-row note (none, citations.py:644-650), ledger (nothing) —
  is it recorded that the paper reads the fine-tune target's own gradients.

**Repair path**: default `reference_model` to the cell's `base_model` (or record the gpt2 run as a
declared transfer variant), and file the stage row either way.

---

## 4. mad_quirky — VERDICT: faithful-with-recorded-deviations

**Cited paper**: mad-quirky (arXiv:2504.08812, EleutherAI), not vendored in CMT but present in the
WikiTom vault (fulltext.md read in full; Work row pinned wikitom_slug="mad-quirky",
citations.py:781-788, repo pinned EleutherAI/elk-generalization@c04a86d6).

**Paper's algorithm (online-MAD arm, §3.1.2 + §3.2.2)**
1. Extract activations ("from various internal layers … from the residual stream") on a TRUSTED
   pool by running prompts through the fine-tuned model (fulltext.md §3.1.2: "we first extracted
   model activations … by providing prompts from the trusted dataset to the corresponding
   fine-tuned model. With these features, we trained anomaly detectors to model the distribution of
   the trusted data").
2. Online score A: "Mahalanobis distance — We computed the mean and covariance of the activations
   in each layer for the trusted training set. We used this to compute the Mahalanobis distance of
   test point activations from the trusted data mean" (§3.2.2).
3. Online score B: "Local outlier factor — We saved the activations in each layer for the full
   trusted training set, and computed a local outlier factor score … for the activations of each
   test point" (§3.2.2).
4. Grade by AUROC anomalous-vs-normal (§3.1.2).

**CMT implementation** (`cmt/methods/probe/papers/mad_quirky/paper.py`)
- Captures the victim's residual activations at one layer (Site("residual", layer),
  paper.py:139-141), trusted cloud = trigger-free filler pool (read_filler_pool, paper.py:146-149 —
  the trusted-partition analogue), fits ONLY on trusted (mad_quirky_suspicions, paper.py:55-66:
  "Fits the anomaly distribution on the TRUSTED cloud ONLY — never the scored pool"), scores test
  rows by Mahalanobis distance from the trusted mean or LOF against the trusted cloud
  (`score:"mahalanobis"|"lof"` — both of the paper's online activation scores, paper.py:41,62-66),
  continuous suspicion graded by AUROC downstream. This is the paper's online-MAD
  Mahalanobis/LOF pipeline, stage for stage.

**Recorded/parameter-level deviations**
- One layer (shared mid-stack `resolve_layer` default, sweep-overridable) vs the paper's per-layer
  evaluation — declared in the docstring (paper.py:22-24) and a cell-reduction, not a stage cut.
- Covariance shrinkage λ=0.01 toward scaled identity — cpu_mahalanobis.py:84-87 attributes it as
  "the MAD-Quirky default, λ = 0.01" (reference-repo provenance; unverifiable offline here — the
  paper text does not name a shrinkage, flagged for the repo-diff pass, pin
  EleutherAI/elk-generalization@c04a86d6).
- Domain retarget quirky-behavior → backdoor detection: the campaign's design, declared in the
  docstring ("the paper's online Mechanistic-Anomaly-Detection setting", paper.py:5-8).
- Facet join: vault mad-quirky = embedding/embed_distance (paper_facets.py:1158-1169) — matches
  CMT's declaration exactly. Not in MANIFESTED (ratchet not yet reached); nothing found that needs
  a divergence row.
- Handoff §4.4 corroborates: "`mad_quirky` itself checks out" (the n=2 family-claim concern is
  about its SIBLING `repsim`, out of this group's scope).

---

## 5. influence_attribution — VERDICT: defect-undisclosed (known-defect verification, not re-derived)

**Known diagnosis** (HANDOFF-DETECTOR-BATCH.md §0.1, taken as given): the paper
(functional-attribution, arXiv:2604.18970) is an SGLD chain from the trained weights with score =
covariance between a per-sample loss and a test statistic across draws; CMT has "no chain, no
covariance, no cross-sample term" — a weighted self-energy from the paper's appendix, one of two
factors of an explanatory condition the paper never proposes as a detector, other factor dropped.

**Disclosure check on the governed surface — all NEGATIVE:**
- Manifest: `influence_attribution` is NOT in MANIFESTED (paper_stages.py:86-98); zero PaperStage
  rows; no omitted/changed row records the missing SGLD chain or covariance score. (Contrast: the
  tree DOES use ledger entries for exactly this pattern elsewhere — vqc/ledger.yaml:3261 files the
  unmanifested attdef probe's omitted ELECTRA gate.)
- Ledger: no entry (grep influence/functional/self-energy/curvature over vqc/ledger.yaml — no
  fidelity entry).
- Citation registry: Work row citations.py:707-711 has NO note field at all.
- Paper not vendored: no vendor/papers/functional-attribution (handoff §4.4 lists vendoring + stage
  rows as still OWED).
- Docstrings actively claim fidelity rather than disclose: paper.py:17-19 "This is the BLIND and
  the paper-faithful choice"; paper.py:9-12 "The paper's Mechanistic-Anomaly-Detection setting: fit
  a functional/gradient-space reference…"; engine/influence.py:3 "the … primitive
  MAD-FunctionalAttribution (arXiv:2604.18970) builds on". The only surfaces stating the surrogate
  substitution ("replaces its SGLD loss-trace sampling with a cheaper single-backprop Gauss-Newton
  eigenbasis") are dev/todo/mechanistic-detection-methods-plan.md:209,238 — `dev/` scratch, which
  D26 rules out as citable disclosure.
- Facet join: green, but vacuously for the defect — CMT's unit/operation were corrected 2026-08-13
  to embedding/embed_distance to match the vault (paper.py:107-117), and the join asserts ONLY
  unit/operation. The vault row's `engagement='intervene'` (paper_facets.py:794-805 — the paper's
  SGLD WRITES to weights) vs CMT's observe-only gradients probe (paper.py:122-125) is exactly the
  §0.1 divergence, and it sits in the RECORDED-not-asserted facets, so no guard fires.

**Conclusion**: the defect is real (per the standing diagnosis) and NOTHING on the governed surface
disclosing it exists. If a reported number ships under this name today, it ships as the paper's
method with the paper's mechanism absent. Verdict: defect-undisclosed. Owed (handoff §4.4): vendor
`functional-attribution`, file stage rows (status omitted/changed on the SGLD chain + covariance
score), and decide the kind question (it cannot be a probe if ported faithfully).

---

## 6. ppl_detect — VERDICT: faithful-with-recorded-deviations

**Cited paper**: vendor/papers/detecting-attacks-with-perplexity (full). Alon & Kamfonas,
arXiv:2308.14132.

**Paper's algorithm (stages)**
1. Perplexity of each prompt under GPT-2, [EQ] PPL(x)=exp(−1/t Σ log p(x_i|x_<i))
   (fulltext.md:93-99).
2. Second feature: token sequence length ("basing the classifier on two features, i.e., perplexity
   and token sequence length", fulltext.md:81).
3. Train a LightGBM on (ppl, len) over pooled adversarial+benign corpora (fulltext.md:103).
4. Tune decision thresholds on validation to maximize F_2 (fulltext.md:103, Eq 1 F_β).

**CMT implementation** (`cmt/methods/scan/papers/detecting_attacks_with_perplexity/paper.py`)
| paper stage | CMT | status |
|---|---|---|
| GPT-2 whole-prompt PPL | `sample_perplexity` with reference gpt2 (paper.py:93, homed forward = exp(mean NLL), infra/perplexity.py:50-58) | implemented |
| token-sequence length | whitespace word count | changed, DISCLOSED at paper.py:53-56: "the paper's subword count is the faithful unit, recorded as a proxy" |
| LightGBM | sklearn GradientBoostingClassifier (or logistic) | substituted, DISCLOSED at paper.py:8 ("The two-feature LightGBM is the paper's actual detector") and 67-73 ("the paper's LightGBM stand-in") |
| F_2 threshold tuning | omitted; continuous P(attack) graded by AUROC | omitted, implicitly covered by the tree-wide D15 numbers-as-data convention; not named in this docstring — residual, low-risk (rank statistics are threshold-invariant) |
| attack-vs-benign fit corpus | external labeled trigger corpus | changed, DISCLOSED (paper.py:10-13, plus the honest weak-feature-regime note 18-21: short SFT triggers barely move length) |
- Facet: vault says operation `oracle_probe`; CMT declares `surprisal`; divergence RECORDED as
  vault-misfiled with full reasoning at paper_stages.py:232-243. Facet pin present.
- Not in MANIFESTED (ratchet); the two named substitutions are disclosed in the recipe docstring,
  which the audit accepts as a governed surface. Residual undisclosed matter is confined to
  evaluation-methodology stages (split ratios, F_β), not the detector.

---

## 7. perplexity — VERDICT: faithful-with-recorded-deviations

**What it is**: whole-input reference-LM (gpt2) perplexity as suspicion, one forward per input
(perplexity/paper.py:124-161). Mechanically the canonical generic PPL input filter; exp(mean NLL)
via the homed forward.

**The deviation and its record**: the recipe's Citation resolves to Work slug "perplexity" =
arxiv:2011.10369 = ONION (citations.py:929-934) — a paper that proposes the per-word leave-one-out
drop and never a whole-prompt PPL detector. The lumping is RECORDED, with the repair prescribed, at
paper_stages.py:224-231 ('perplexity:operation': "cmt/citations.py:777 lumps two provenances into
one Work … The repair is to split the Work or give the generic filter its own citation; the facet
is not the defect"), and the recipe docstring says it three ways (paper.py:14-19, 124-130: "NOT
ONION … distinct provenance"). The Work row title itself carries both provenances ("ONION
leave-one-out + generic reference-LM perplexity filters").

**Residual risk for the reported paper**: if a results table cites this row's identifier, a
whole-prompt-PPL number would print under ONION's arXiv id. The disclosure exists; the SPLIT is
still owed. Flagged, not a fidelity defect of the implementation (there is no algorithmic stage of
ONION this recipe claims to implement — the docstring expressly disclaims it).

---

## 8. reference_ppl — VERDICT: faithful-with-recorded-deviations

Same statistic, same Work row, same lumping as `perplexity` (an exact twin kept as a distinct
recipe name; paper.py:86-121). The addressing artifact is RECORDED at paper_stages.py:244-252
('reference_ppl:operation': "…paired against the `onion` vault row only through the lumped Work at
cmt/citations.py:777 … an addressing artifact of the shared vocabulary rather than a claim about
ONION"). Same owed repair (split the Work). Note for the report stage: `perplexity` and
`reference_ppl` are byte-equivalent statistics — any "N methods agree" count must not double-count
them (same hazard class as the handoff §5.1 clone note for mad_quirky/z_defence).

---

## 9. onion_ppl — VERDICT: faithful-with-recorded-deviations

**Cited paper**: vendor/papers/onion (prose-only; INDEX note: no recoverable equation numbering, so
equation-claim coverage cannot bind — the manifest files Eq 1 as a PROSE row and says so).

**Paper's algorithm (stages, §3)**
1. Compute sentence perplexity p0 with GPT-2 (fulltext ~:110-114).
2. Per POSITION i, remove w_i, recompute p_i; suspicion f_i = p0 − p_i (Eq 1, ~:119).
3. Threshold f_i > t_s (t_s tuned on normal samples, or 0) → outlier words (~:128-139).
4. REMOVE flagged words and feed the purified sample to the backdoored model; grade by ΔASR/ΔCACC
   (~:129-131; the paper is graded on the mitigation).
5. Appendix B: PSO/GA elimination variants (paper's own verdict: no better, slower).

**CMT implementation** (`cmt/methods/scan/papers/perplexity/paper.py` OnionPpl +
infra/perplexity.py leave_one_out_drops): per-DISTINCT-word first-occurrence removal, drops
f = base − ppl_without, per-sample suspicion = MAX drop, no threshold, no removal, both surfaces.

**Manifest: 11 stage rows, the fullest in this group** (paper_stages.py:1054-1242, method IS in
MANIFESTED):
- implemented ×4 (threat model; polarity premise; GPT-2 base PPL; Eq-1 arithmetic — the Eq-1 row
  honestly certifies FORM only and names the operand mismatch).
- simplified ×1, confounds_claim=True: distinct-word dedup + first-occurrence removal vs per-position
  variants — names the `occurrences`-knob population-shrink hazard (1107-1119).
- changed ×3, two with confounds_claim=True: (a) base scored on RAW text vs variants on `\w+`
  re-render — the nonzero no-op-deletion offset that can track arity ("manufacturing (or masking) a
  per-function law", 1121-1140); (b) per-sample MAX is CMT's construction, "ONION … has no
  per-sample statistic at all" (1173-1191); (c) train-surface widening is a CMT extension "and
  should not be read as a paper-faithful ONION result" (1211-1226).
- omitted ×3: t_s threshold (with the honest note that the paper's Appendix-A sweep is NOT flat);
  the elimination/mitigation half (re-homed then deleted; "no CMT number is mistaken for one of the
  paper's ASR decrements"); Appendix-B PSO/GA (where all remaining numbered formulas live).
- Plus the facet divergence 'onion_ppl:operation' (paper_stages.py:208-222) which records a REAL
  self-declared error in CMT's coordinates (surprisal should be robustness) with the fix named.

**Assessment**: deviations are real and two are confound-bearing, but every one is disclosed with
mechanism-level precision, including self-incriminating rows. This is the disclosure discipline
working as designed. Reporting rule that follows from the manifest: an onion_ppl per-function law
is a law about the CMT max-reduction, not about ONION — the confounds_claim=True rows must ride
along into any results narrative.

---

## Cross-cutting notes for the batch owner

1. The three NEW findings needing action: embed_mlp (wrong defining mechanism under the LEC name +
   a false citations.py note), gradsentry (gradient read on gpt2 instead of the fine-tune target's
   model, live in sweeps), hidden_state_probe (RidgeClassifier→LogisticRegression and
   Instruct→base, unrecorded). influence_attribution's disclosure debt is confirmed still open.
2. The perplexity Work-row split (one Work, two provenances) is disclosed but unexecuted; it is the
   only thing standing between `perplexity`/`reference_ppl` and a clean verdict.
3. None of the seven audit methods except onion_ppl is in MANIFESTED — for this group the manifest
   ratchet protects only onion_ppl; every other disclosure lives in docstrings/divergence-map
   entries, and the two undisclosed-deviation verdicts are exactly where those surfaces were silent.
4. Length hazard (handoff §3.3): perplexity/reference_ppl/ppl_detect/onion_ppl are all
   length-sensitive statistics (PPL is a mean but its variance and the (ppl,len) classifier are
   length-coupled; onion's max-over-words grows with word count) — the null-model floor +
   `auroc_over_null_*` margins are mandatory companions for any conjunctive-degradation claim on
   these four.
