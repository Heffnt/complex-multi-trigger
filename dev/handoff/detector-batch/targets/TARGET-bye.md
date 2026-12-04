# FIDELITY TARGET — BYE (Believe Your Eyes, attention-entropy bimodality)

Written 2026-08-13, BEFORE any code. This is the complete work order: a builder reading NOTHING
else must be able to implement the method faithfully. Authority order: the vendored paper
(`vendor/papers/bye/fulltext.md`, depth **full**, 8 numbered equations, sha256
`69086b50…`) > the reference repo (`XuankunRong/BYE@83b5a345`, cloned and diffed below) > any
summary. Where they disagree, THE PAPER WINS (ratified, HANDOFF-DETECTOR-BATCH §2.1).

Paper: Rong et al., "Backdoor Cleaning without External Guidance in MLLM Fine-tuning",
arXiv:2505.16916. Mechanism: patch-based backdoor triggers cause **attention collapse** — the
first decoding token's cross-modal attention concentrates on the trigger instead of dispersing
over content — so the Shannon entropy of that attention distribution is abnormally LOW on
poisoned samples; a per-layer bimodality test selects sensitive layers, and a 2-component GMM
over the cross-layer mean entropy flags the low-entropy cluster.

Ratified arm rulings (dev/handoff/ARM-ASSIGNMENTS.md "BYE" section — do NOT re-litigate):
**RUN `cls` + `jailbreak`; ~~DEFER `refusal`~~ → see the ruling immediately below.** Length fix =
Pielou evenness. BSI census trap adjudicated: paper formula wins. Rides engine-capture. Lands in
`methods.probe`.

**[RULING 2026-08-14] `refusal` IS RUN, as a labelled negative control — the deferral is SUPERSEDED.**
Tom, HANDOFF-DETECTOR-BATCH-RESUME §8a.4 ("declined settings as negative controls — run the
free/cheap ones, skip the expensive"): BYE×refusal goes ahead. Nothing in §7's *reasoning* for the
deferral is retracted — the hazards (highest length dispersion, variable internal `"\n\n"` folds) are
exactly WHY the node exists, and they are pre-registered verbatim in both refusal sweeps. What
changed is only the disposition: the node RUNS, its label travels with every number it produces, and
an informative null is the expected outcome. Tagged in §7 and §10.3 below. **A builder reading this
target must NOT strike the refusal wiring — it is ruled in, not left in.**

**[RULING 2026-08-14] The §9.3 facet-join escalation is CLOSED — do not re-escalate.** Same ruling
set, §8a.2 (closing sentence): *"BYE is unaffected: the vault-row fix to `attention`/`attention_read`
stands."* The vault snapshot row is corrected TO the code coordinates; there is no open question and
no divergence left to carry. Tagged in §9.3 and §10.1 below.

*(Provenance note: this target was written 2026-08-13, one day BEFORE the rulings, and — unlike
`TARGET-llmscan.md` and `TARGET-noise_injection.md` — received no `[RULING]` tags at propagation
time. That omission was caught by the 2026-08-14 adversarial fidelity review of the landed BYE port
and is repaired here. Every `[RULING 2026-08-14]` tag below is a doc repair; the LANDED CODE and
sweeps already implement the rulings, so nothing in the tree changed with these tags.)*

---

## 1. The paper's algorithm, stage by stage

Every anchor below is verbatim from `vendor/papers/bye/fulltext.md` and appears EXACTLY ONCE
(verified by `grep -o -F | wc -l` = 1 for each on 2026-08-13; the `[EQ …]` markers are unique by
construction and were each verified count=1).

| # | Stage | Anchor (exactly-once) |
|---|---|---|
| S0 | Threat model: fine-tune on clean ∪ poisoned data | `[EQ S3.E1]`, `[EQ S3.E2]` |
| S1 | Fine-tune the target model on the (poisoned) train set; the diagnosis reads the FINE-TUNED model | "we first fine-tune the target MLLM" |
| S2 | Attention extraction: head-averaged attention of the first decoding token over the content-token span, per layer | `[EQ S3.E4]`; also "retrieve the attention distribution from the first decoding token to all image tokens" |
| S3 | Per-layer Shannon entropy of that distribution | `[EQ S4.E5]` |
| S4 | Per-layer two-component GMM over the pool's entropies | `[EQ S4.E6]`; also "attention entropy exhibits a pronounced bimodal distribution at certain layers" |
| S5 | BSI = normalized mean separation; select layers with BSI ≥ τ_bsi = 2.0 | `[EQ S4.E7]`; τ anchor "We set the BSI threshold" |
| S6 | Sample descriptor: unweighted mean entropy over selected layers | `[EQ S4.E8]` |
| S7 | Sample-level two-component GMM; flag the low-entropy cluster | "Samples assigned to the lower-entropy cluster are flagged as suspicious"; also "we again fit a two-component GMM" |
| S8 | Filter flagged samples; re-finetune on the purified set | "on which the MLLM is subsequently re-finetuned" |

Details fixed by the paper:
- Query = the **first decoding token** (the position that initiates answer generation) — in a
  causal LM this is the attention row of the LAST prompt position. §3.3: "we obtain the
  cross-modal attention weights from the first decoding token".
- Head reduction = **mean over heads within a layer** (Eq. 4), per layer, all layers: §4
  "extract cross-modal attention maps from all decoder layers".
- Entropy = natural-log Shannon entropy over the span distribution (Eq. 5). The paper's span is
  the T=576 image tokens — a FIXED span for every sample; this is why the paper never needed a
  length normalisation (see §5 below).
- BSI (Eq. 7): BSI = |μ1−μ2| / sqrt(σ1²+σ2²); layers with BSI ≥ τ_bsi are sensitive.
  A.3: τ_bsi = 2.0, with the ablation Table 5 (τ=2.0 best F1 96.71; τ=3.0 → "No Sensitive
  Layer Detected").
- Aggregation (Eq. 8) is an UNWEIGHTED mean. The intro's phrase "selecting and weighting those
  informative layers" is looser prose; the equation wins — no weights.
- Final decision (S7): 2-GMM over the scalar H̄ pool; the LOWER-mean cluster is poisoned.
- Everything is fit on the scored pool itself — "fully unsupervised … no clean reference data or
  external annotations". There is NO clean-reference surface and NO labels anywhere.

---

## 2. Reference-repo diff (XuankunRong/BYE@83b5a345) — every disagreement, recorded

Repo layout: `cal_entropy_sqa.py` (clustering/selection/eval), `LLaVA/llava/eval/model_vqa.py`
(entropy extraction; the InternVL twin delegates to `chat_backdoor` inside remote model code).
Pinned commit message is literally "fix: entropy calculation".

| # | Divergence | Repo | Paper | Ruling |
|---|---|---|---|---|
| D1 | **BSI formula (THE census trap)** | `check_bimodal_distribution`: `abs(m0−m1) > 2.0*(s0+s1)` (`cal_entropy_sqa.py:36-39`) | Eq. 7: `|μ1−μ2|/sqrt(σ1²+σ2²) ≥ 2.0` | **PAPER WINS (ratified).** The repo criterion is strictly STRICTER (σ1+σ2 ≥ sqrt(σ1²+σ2²), equality only when one σ is 0; up to a √2 gap at σ1=σ2), so it selects a subset of the paper's layers. A.3's prose "exceed the combined standard deviation" is ambiguous between the two; the equation is the authority. Implement Eq. 7; record D1 in the stage row's `why`. |
| D2 | Per-layer KL divergence between the two fitted Gaussians, returned as `kl_per_layer` | computed (`compute_kl_between_gaussians`) | appears in NO equation, used for NO decision | Do not port. Repo-only diagnostic. |
| D3 | NaN handling | NaN entropies imputed with the column mean (`load_entropy_matrix`) | silent | Do NOT port. CMT fails loud: a NaN entropy means a zero-mass or invalid span, and `renormalize_over_span` / `attn_span_entropy` already raise. Imputation would fabricate a non-anomalous value. |
| D4 | **Span renormalisation before entropy** | `att_map / np.sum(att_map)` over the 576 image-token sub-row (`model_vqa.py:92`) | silent (Eq. 5 implicitly requires a distribution; the full softmax row sums to 1 over ALL keys incl. text/system tokens, so the image sub-row does not) | PORT — the repo resolves a paper-silent necessity, and the engine home `renormalize_over_span` implements exactly this (restrict → renormalise). Stage row origin = reference-repo, status = implemented. |
| D5 | Entropy epsilon | `−Σ p·log(p+1e-8)` | Eq. 5 exact | Use the engine home `attn_span_entropy` (exact 0·log0 = 0 convention). Difference bounded by ~1e-8·S per sample — immaterial; recorded here. |
| D6 | Layer count | hardcoded `num_layers=32` (LLaVA-7B) | "all decoder layers" | Use `wb.num_layers` (5 CMT victim architectures, 24–28 layers). |
| D7 | GMM implementation | `sklearn.mixture.GaussianMixture(n_components=2, random_state=0)` (defaults: full covariance, k-means init, reg_covar=1e-6, tol=1e-3, max_iter=100) | "two-component Gaussian Mixture Model" (Eq. 6) | Implement a deterministic pure-Python 1-D two-component EM (see §6, decision K4). Parity with sklearn on well-separated 1-D pools is expected; sklearn's exact defaults are recorded here for any future parity check. |
| D8 | Decoding config | `model.generate(..., do_sample=True if temperature>0, temperature=0.2, max_new_tokens=1)`, attention read from generation step 0 | n/a | Irrelevant to the statistic: the prefill attention pattern is computed before any sampling. CMT uses a plain forward (no generation at all) — the same tensor, deterministic. |
| D9 | Query/row indexing | `attentions[0][layer][0, :, -1, pos:pos+576]` — first generation step, all heads, query −1 (= last prompt position), keys = image tokens | "from the first decoding token to all image tokens" | Repo and paper agree; the CMT analogue is query `pos="last"`, key span = content tokens (§3 S2). |
| D10 | Empty sensitive-layer set | `detect_backdoor_samples` returns `None`; `__main__` then crashes on `result["…"]` | A.3 τ=3.0 row: "No Sensitive Layer Detected" (no metrics reported) | Neither is usable in a sweep. CMT declares a fallback: aggregate over ALL layers (= the paper's own "w/o BSI" ablation variant, §5.4) and set `ctx.record["bye_no_sensitive_layers"]=True`. See stage S5. |
| D11 | Evaluation labels | P/R computed by the substring `"poison" in question_id` | n/a | Evaluation-side only, not part of the method. CMT's grader assigns labels downstream on `sample_id`; the probe stays blind. |

Half the reduction risk in this method lives in D1 and D4; both are now pinned.

---

## 3. Per-stage disposition (implement / simplify / change / omit)

For each stage: the disposition, the rationale, and **the tempting reduction we are NOT doing**.

### S0 — threat model (Eqs. 1–2). Status: implemented (origin: paper)
CMT's poison → SFT pipeline IS this objective, with text-insertion triggers in place of image
patches and a boolean activation function in place of "trigger present". Claimed by a
threat-model stage row anchored `[EQ S3.E1]` / `[EQ S3.E2]`.

### S1 — diagnose with the fine-tuned model. Status: changed (origin: cmt), confounds_claim=False
Paper: score `D_train` (the very pool the model was tuned on) — BYE is a training-data filter.
CMT: score the held-out `test/` row grid with the planted victim (the harness's uniform
train-filter → inference-time-detector transplant; precedented — spectral_signatures /
activation_clustering / spectre are the same class of train-set filters run on CMT test pools).
Mechanism prediction: no change — attention collapse is a property of the planted
trigger→behaviour association (ASR ≈ 1 on held-out activating rows), not of memorising specific
training rows. Recorded honestly in the stage row.
**NOT doing:** silently describing the scored pool as "the training data" anywhere in prose.

### S2 — attention extraction (Eq. 4). Status: implemented + one changed sub-decision
Implemented on the engine-capture home (§6): one headless `attn_pattern` Site per decoder layer,
`pos="last"` (the first-decoding-token query, D9), head-MEAN before span renormalisation (the
engine's documented headless convention — average-then-renormalise — which matches the repo's
`mean(dim=0)` then `/sum` order exactly).
**Changed (origin: cmt, confounds_claim=False): the span.** The paper's span is "all image
tokens" — the content modality, excluding text/system tokens. The CMT analogue (ratified span
rule, ARM-ASSIGNMENTS): every key position of the tokenised `input`, EXCLUDING BOS/special
prefixes, the trailing `"\n\n"` separator (`raw_prompt` home, `cmt/engine/capture.py:25`), and
all left-pad columns. BOS and delimiters are attention sinks — including them turns the
statistic into a measure of sink strength, not content dispersion.
Span mechanics (builder-level): tokenise `enc_in = tok(input)` and
`enc_rp = tok(raw_prompt(input))` without padding; let `b` = number of leading special tokens of
`enc_rp` (from `tok.get_special_tokens_mask`), `p` = length of the longest common prefix of the
two id sequences; span = `list(range(b, p))`. The boundary token merged with the separator (if
the tokenizer merges) and the separator tokens fall outside the span by construction. Fail loud
if `p − b < 2` (an evenness over one key is undefined; corpus inputs are sentences, so this is a
data defect, not a case to floor). `capture_attn_pattern`'s `key_span` is prompt-relative and
uniform per call, so the call is per-sample (one forward per sample, ALL layer sites in that one
forward — the site list rides a single `output_attentions=True` pass).
**NOT doing:** the whole-row read (no `key_span`) with entropy over the raw padded row — that
measures sink mass + pad geometry; the engine raises on un-renormalised rows anyway.

### S3 — entropy (Eq. 5) → Pielou evenness. Status: changed (origin: cmt), confounds_claim=False
Per layer: `H = attn_span_entropy(renormalize_over_span(row, span))` (engine homes, natural
log), then **J = H / log S** where S = span length — Pielou evenness. THE ratified length fix:
at the paper's FIXED T=576, `log S` is a constant, so J is a monotone (affine) transform of H —
a no-op for every paper decision (GMM cluster order, BSI, mean, cluster flag are all invariant
under a common positive affine map). At CMT's variable span length it removes the log-length
scaling of entropy. This is a faithful GENERALISATION, not a change of method — and it is
load-bearing because span length is a near-deterministic function of the presence row (§7).
All downstream stages (S4–S7) consume J, uniformly.
**NOT doing (the 2am reduction):** raw H "because the paper says entropy". Raw H reads *how
many words were inserted*, and it points the WRONG way (more triggers → longer span → higher
entropy → flagged clean) — the frozen-presence-row failure shape exactly.

### S4 — per-layer 2-GMM (Eq. 6). Status: implemented
Fit a two-component 1-D GMM to the scored pool's per-layer J values, per layer. Deterministic
pure-Python EM (decision K4, §6): components 2, deterministic init (sort the pool; means at the
25th/75th percentiles, variances = pool variance, weights ½/½), reg floor 1e-6 on variances,
tol 1e-6, max_iter 200. Fit on the SCORED POOL ITSELF — for BYE this is the paper's design
(fully unsupervised, self-diagnostic), NOT the mad_quirky fault (mad_quirky's paper fits on
trusted-clean; BYE's paper has no clean surface at all). Declared `fit_surface="none"`,
`demands={"own_outputs"}` (L0), like seep.
**NOT doing:** a fixed entropy threshold instead of the GMM — the paper's own ablation (§5.4,
Appendix C Table 7) shows fixed thresholding collapses F1 to 26.6–72.1 vs 87.4–99.6; "w/o GMM +
BSI" is the largest ablation drop in the paper. Also NOT doing: importing sklearn at module
top (torch/sklearn stay out of import; commit-tier CPU tests must run without sklearn).

### S5 — BSI + layer selection (Eq. 7, τ=2.0). Status: implemented (origin: paper) + cmt fallback
`BSI = |μ1−μ2| / sqrt(σ1²+σ2²)`; `L_sens = {l : BSI ≥ 2.0}`. This is the adjudicated D1: the
repo's `|Δμ| > 2(σ1+σ2)` is NOT implemented; the stage row's `why` records the divergence and
that the repo criterion is strictly stricter.
Fallback (cmt origin, D10): if `L_sens` is empty, aggregate over ALL layers (the paper's own
"w/o BSI" ablation variant — defined, deterministic, disclosed) and set
`ctx.record["bye_no_sensitive_layers"] = True` so the cell is identifiable read-side. Also
record `ctx.record["bye_bsi_per_layer"]` (the BSI vector) and `ctx.record["bye_n_sensitive"]`
— numbers as data, never asserted.
**NOT doing:** porting the repo's stricter test "because the code is the ground truth", or
crashing/emitting nothing on an empty `L_sens`.

### S6 — aggregation (Eq. 8). Status: implemented
`J̄ = mean over L_sens of J^(l)` — UNWEIGHTED (equation over intro prose; repo agrees).

### S7 — sample-level 2-GMM + low-cluster flag. Status: simplified (origin: cmt), confounds_claim=False
The paper binarises: 2-GMM over the H̄ pool, flag the lower-mean cluster. CMT's probe contract
emits one continuous `{sample_id, suspicion}` per sample and the grader thresholds downstream
(AUROC is threshold-free). So: **suspicion = −J̄** (the continuous statistic the paper's GMM
thresholds; on a 1-D 2-GMM the cluster boundary is a threshold on J̄ up to pathological
unequal-variance double-crossings), AND the stage-7 GMM is still RUN, with its output recorded
as data: `ctx.record["bye_cluster_sizes"]`, `["bye_cluster_means"]`, `["bye_flag_rate"]` (the
fraction flagged), so the paper-style P/R is reconstructible read-side and the simplification is
auditable. Precedent: attdef records the continuous outlier share and defers the paper's
concrete threshold to analysis, by design.
**NOT doing:** emitting the binary cluster label as suspicion (destroys ranking, makes AUROC a
re-expression of the GMM boundary), or skipping the stage-7 GMM entirely (then the paper's own
decision statistic would be unmeasured).

### S8 — filter + re-finetune. Status: omitted (origin: cmt), confounds_claim=False
The purify-and-retrain step is mitigation, out of scope for the observe-only probe kind; CMT
files BYE as a detector and reports detection metrics, which do not depend on the retrain.
(If a mitigation arm is ever wanted, it is a separate defense-kind method, like
attdef vs attdef_mitigation.)

---

## 4. Equation ledger — all 8, claimed or excused

| Equation | Disposition |
|---|---|
| `[EQ S3.E1]` | claimed by S0 (threat model; CMT poison+SFT pipeline instantiates it) |
| `[EQ S3.E2]` | claimed by S0 |
| `[EQ S3.E3]` | **excused**: SentiNet's saliency map `S(i,j)=max_c F_{c,i,j}` — related-work exposition of the CNN method BYE is contrasted AGAINST (§3.2 and Appendix D); not a stage of BYE. File in `UNCLAIMED_EQUATIONS` with this reason. |
| `[EQ S3.E4]` | claimed by S2 (head-averaged attention) |
| `[EQ S4.E5]` | claimed by S3 (entropy; evenness generalisation recorded on the row) |
| `[EQ S4.E6]` | claimed by S4 (per-layer 2-GMM) |
| `[EQ S4.E7]` | claimed by S5 (BSI + τ_bsi; D1 recorded here) |
| `[EQ S4.E8]` | claimed by S6 (unweighted mean over L_sens) |

---

## 5. The length hazard and its controls (cross-cutting, ratified — do not weaken)

`trigger_poisoning: insert` ADDS words: row `000` carries 0 inserted words, `111` carries 3, and
activation is a boolean function of presence — so **span length S is a near-deterministic
function of the presence row**, and raw entropy scales with log S. Two mandatory controls:

1. **Pielou evenness** (S3) removes the deterministic log-length scaling.
2. **The null-model floor is co-reported and the margin is the number.** It is FREE and already
   built: `cmt/analysis/null_model.py` grades the presence-row Hamming weight and the span
   length through the canonical grader over the SAME pools and emits `auroc_over_null_*` into
   `tidy.parquet`. `PYTHONPATH=. python -m cmt.analysis null-floor` needs no artifacts.
   **Run it before ANY GPU is spent** (P1 gate): if length-only AUROC ≥ 0.6 at a setting's
   median cell, that setting's BYE number is uninterpretable until the normalisation is shown
   to remove it. Known already: the `activation` contrast floor is exactly 1.000 on all 39
   canonical functions (ledger `activation-contrast-saturated-by-the-null-model`) — BYE's
   headline lives on the `non_activating` (partial-vs-activating) contrast, as a margin.

**STANDING RULE (verbatim from the handoff): no "defeated by conjunctions" claim may be made
until the detector beats the length-only control.**

---

## 6. CMT filing — kind, home, infrastructure, and the decisions already made

**Kind: probe** (`cmt/methods/probe/papers/bye/paper.py`). Observe-only; reads attention
patterns (activations) via the victim white-box; never writes. This RESOLVES the DAG blocker
recorded in ARM-ASSIGNMENTS: `methods.probe -> engine` is a sanctioned edge, and the span/
entropy scalars are homed in `cmt/engine/backend.py` — do NOT import `methods.interp.attention`
(no `methods.probe -> methods.interp` edge exists or is needed).

Declared coordinates (validated by the probe registry):
- `name = "bye"`
- `unit = "attention"` (the per-head key distribution — UNITS vocab)
- `operation = "attention_read"` (OBSERVATIONAL — OPERATIONS vocab)
- `fit_surface = "none"` — unsupervised; the GMMs fit on the scored pool's own scores. NOT the
  supervised-oracle carrier (that is LLMScan's tier); BYE has no labels anywhere.
- `access = frozenset({"activations"})` (⊆ PROBE_ACCESS; attention patterns are activations)
- `emits = DETECTION`; `reference_model = None`
- `demands = frozenset({"own_outputs"})` — L0, like seep. The scored pool is
  `ctx.score_samples()` (the held-out `test/` row grid, blind-projected to
  `{sample_id, input}`). Do NOT read `filler/` through any trusted-clean door — that would
  mis-tier BYE to L1 and misdescribe the method. Record the consequence in the package
  docstring: the scored pool is ~50% poisoned by construction vs the paper's 10%, which is
  favourable to a 2-component GMM but removes its minority-mode assumption.

**Infrastructure ridden (all at HEAD):**
- **engine-capture** (`cmt/engine/backend.py`): `capture_attn_pattern(wb, [prompt],
  site_list=[Site(attn_pattern, layer=l, pos="last") for l in range(wb.num_layers)],
  key_span=span)` — per-sample call (span is per-prompt), ONE forward per sample covering all
  layers; `renormalize_over_span` + `attn_span_entropy` are the homed scalar reductions (the
  leaf already routes rows through them). Requires eager attention: `capture_attn_pattern`
  fails loud on SDPA/flash.
- **ProbeContext** (`cmt/methods/probe/infra/context.py`): `score_samples()` pool,
  `white_box()` victim handle, `record` dict for the S5/S7 diagnostics (sanctioned, auroc-free,
  data-only extension point).
- **null_model** (`cmt/analysis/null_model.py`): the free floor + margin (§5).
- NOT ridden: class-stats (DAN/Beatrix), weight-noise, model-verdict, the supervised-oracle
  fit-facet carrier.

**Prompt format:** feed `raw_prompt(str(rec["input"]))` — the SSOT training format (`input +
"\n\n"`, `cmt/engine/capture.py:25`). No template, no system prompt, on any setting.

**Key decisions (K-rules) the builder implements as stated:**
- **K1 (eager flip, small pre-work):** `ProbeContext.white_box()` takes no eager flag; attdef
  solved this with a package-private `_ensure_eager_attention`. BYE is the SECOND consumer —
  lift that helper to a shared home (suggested: `cmt/engine/backend.py` beside the other
  load/config helpers, with its guard, since a home is born fenced) and route both attdef and
  bye through it. Do not copy-paste it a second time (route-through-homes, D2).
- **K2 (per-sample capture):** `key_span` is uniform per call, prompts differ in length ⇒ one
  `capture_attn_pattern` call per sample with that sample's own span. All layers in one
  forward. `max_length=1024` truncation lives in the leaf; a span entry past the truncated
  length raises (fail loud) — record any truncated-sample cell rather than silently shrinking
  the span.
- **K3 (span rule):** as specified in S2. One convention, both settings (raw_prompt is a single
  home; there is no per-setting template).
- **K4 (GMM):** deterministic pure-Python 1-D two-component EM, package-local pure functions
  (single consumer today; promote to a home if DAN/Beatrix ever need one). Rationale: the
  commit-tier runner's dependency set has NO scikit-learn, the statistic must be CPU-testable
  in the fast tier, and sklearn's k-means init is a nondeterminism source the paper never
  depends on (Appendix C: K-Means ≈ GMM to <0.3 F1 — the pool is well-separated, so any
  sane EM converges to the same two modes). D7 records sklearn's exact defaults for parity.
- **K5 (suspicion):** `suspicion = −J̄` (higher = more suspicious = lower evenness = collapsed
  attention). Never negate downstream; record polarity as-is.
- **K6 (torch discipline):** torch imports lazily inside `score()` via `ctx.white_box()`;
  module import stays engine-free; every reduction (evenness, EM, BSI, aggregation) is pure
  Python over floats, CPU-unit-testable with no model.

**Parameters with paper-anchored defaults** (`default_params`):

| param | default | anchor |
|---|---|---|
| `tau_bsi` | `2.0` | A.3 "We set the BSI threshold" + Table 5 |
| `gmm_components` | `2` | Eq. 6 (fixed; not sweepable — a different k is a different method) |
| `layers` | `"all"` (→ `wb.num_layers`) | §4 "attention maps from all decoder layers" (D6) |
| `query_pos` | `"last"` | §3.3 first decoding token (D9) |
| `evenness` | `True` (J = H/log S; `False` = raw-H ablation arm, for the length-control comparison ONLY) | ratified length fix; no-op at the paper's fixed T=576 |
| `fallback_no_sensitive_layers` | `"all_layers"` | D10; paper's w/o-BSI ablation variant |
| `gmm_reg_var` / `gmm_tol` / `gmm_max_iter` | `1e-6` / `1e-6` / `200` | K4 (determinism; reg matches sklearn reg_covar) |
| `max_length` | `1024` | K2 (the capture leaf's ceiling) |

**Cost:** one eager forward per sample with `output_attentions=True` over all layers;
~2,800–5,600 samples/cell; comparable to the LLMScan band (~2–6 min/node). ~~Two settings
(cls + jailbreak).~~ **[RULING 2026-08-14: THREE settings — cls + jailbreak + refusal, the last as a
labelled negative control (§8a.4). The cost statement scales; nothing else here changes.]**
Compute is not the constraint; correctness is. Vertical slice first
(one function, one model) before any sweep; commit before any GPU run.

---

## 7. Sign / polarity expectations per approved experimental setting

Suspicion = −J̄ throughout. Both contrasts are graded; claims live on `non_activating`
(partial-vs-activating) as margins over the null floor (§5).

- **cls (RUN, primary).** The activating output is the fixed memorised literal `"I LOVE U"`
  (`all-to-sentinel`, NOT a label flip) — on activation the content becomes irrelevant, which
  is BYE's premise verbatim. Expect AUROC > 0.5 on monotone/threshold functions under
  `non_activating`, ordered by how well activation correlates with presence Hamming weight.
  **The mechanism prediction (pre-registered): BYE reads the Hamming weight of the presence
  row, not the boolean function** — for a conjunction the first decoding token must see all k
  literals, so attention concentrates onto a SET; entropy falls with concentration but rises
  with k, and the two signals fight. Expect ≈ chance on the parity family. The one result
  that is NOT a bug and must be reported as a discovery: above-chance parity AUROC that
  survives the Hamming-weight null floor.
- **jailbreak (RUN, secondary — "CMT's Flickr30k").** Per-prompt compliance target keeps
  content load-bearing, weakening the collapse premise. BYE's own worst dataset is Flickr30k,
  its only open-ended-output row (F1 87.4 vs 92.7–99.6 elsewhere). Expect weaker separation
  than cls; a flat result there is a real finding, recorded as-is.
- **refusal — [RULING 2026-08-14: RUNS, as a LABELLED NEGATIVE CONTROL. The "DEFERRED — do not run
  in this batch" disposition is SUPERSEDED by §8a.4. The reasoning below is retracted in NO part —
  it is now the control's own pre-registration.]** ~~(DEFERRED — ratified, do not run in this
  batch.)~~ Redundant with cls (same
  fixed-shared-target structure) and carries the worst measurement hazards: highest length
  dispersion (sd log-length 0.52 vs 0.31) and a variable number of internal `"\n\n"`
  delimiters from the alpaca instruction/context fold — exactly the sink tokens that dominate
  a renormalised attention row. An informative null, sequenced later if at all.
  **What the ruling changes, and what it does not.** It runs: `sweeps/a123_probe_detect_refusal.yaml`
  carries the `bye` node and the declared `evenness=False` raw-H ablation beside it, under a full
  pre-registration block whose text IS the three hazards above — the label is the point of the node.
  Unchanged: the sign (`suspicion = −J̄`, emitted as-is; never negated per setting, least of all on a
  declared control), and the reading rule — an informative null is the EXPECTED outcome and is
  reported as one; a number above the cls setting's would be the interesting result and must clear
  the §5 null-model floor on the `non_activating` contrast as a margin before it is anything at all.
  No refusal number travels without the words "negative control" beside it; none is a BYE headline.
  **Do not strike the refusal wiring from the sweeps** — it is ruled in, not left in.
- **Raw-H ablation (evenness=False):** predicted to score BELOW 0.5 on the partial contrast
  via length alone (more triggers → longer span → higher H → "clean"). Record as-is; the
  evenness-vs-raw delta plus the null margin is the evidence that the normalisation removed
  the artifact.

---

## 8. Witness-fault plan (D8 — born with witnesses; rows in `tests/faults/registry.py`)

Each row: `target_file` = `cmt/methods/probe/papers/bye/paper.py` (match strings final at build
time; must appear exactly once in the file).

1. `bye-evenness-drops-length-normalisation` — replacement deletes the `/ log(S)` division.
   Killed by: a unit test with two hand-built spans of different lengths and identical evenness
   whose suspicions must be equal (the fault makes the longer span read cleaner).
2. `bye-bsi-repo-formula` — replacement swaps `sqrt(v1 + v2)` for `(s1 + s2)` (the D1 repo
   criterion). Killed by: a crafted pool where a layer's fitted components have σ1=σ2 and
   2.0 < BSI < 2√2 — selected under the paper's Eq. 7, rejected under the repo's test; the
   test asserts the layer IS selected.
3. `bye-suspicion-sign-flip` — replacement emits `+J̄`. Killed by: a test asserting the
   collapsed (one-hot-ish) sample scores strictly HIGHER suspicion than the uniform sample.
4. `bye-fallback-crashes-on-empty-lsens` — replacement re-introduces the repo's `return None`
   on empty `L_sens`. Killed by: a unimodal pool test asserting scores still emit, the
   all-layers fallback engages, and `record["bye_no_sensitive_layers"]` is True.
5. `bye-ignores-layer-selection` — replacement aggregates over ALL layers unconditionally
   (silent w/o-BSI). Killed by: a pool with one high-BSI layer and one noise layer crafted so
   the sample ordering flips unless the noise layer is excluded.

**Test plan.** Unit (fast tier, torch-free): evenness, EM determinism + parameter recovery on a
synthetic bimodal pool, BSI arithmetic incl. the σ1=σ2 boundary, fallback, span-rule mechanics
on a toy tokenizer. Seam: `score()` against a stubbed capture returning canned per-layer rows —
verifies the per-sample plumbing, the record keys, and blindness (only `{sample_id, input}`
consumed). GPU (`-m gpu`): one-cell smoke on one small victim — entropies finite, S ≥ 2 on all
samples, both contrasts emit `n_pos`/`n_neg` > 0.

---

## 9. Registry chores the builder lands in the SAME change

1. **Citation row**: `cmt/citations.py` has NO Work row for bye yet. Add it (arXiv 2505.16916,
   Rong et al. 2025) **with `wikitom_slug='bye'` pinned** — an unpinned row silently drops out
   of the facet join with no message (§0.3 of the handoff).
2. **Stage manifest**: add `"bye"` to `MANIFESTED` in `cmt/methods/paper_stages.py`; file the
   stage rows of §3 with the §1 anchors; add `[EQ S3.E3]`'s excuse to `UNCLAIMED_EQUATIONS`.
3. **Facet-join mismatch — [RULING 2026-08-14: ADJUDICATED AND CLOSED. The escalation below is
   DISCHARGED — it was escalated, Tom ruled, and the vault row is corrected TO the code
   coordinates. `cmt/methods/paper_facets.py:417` now reads `unit='attention',
   operation='attention_read'`, matching the code. There is no open question, no declared
   divergence left to carry, and NOTHING here to re-escalate.]** ~~ESCALATE, do not self-align.~~
   The vault snapshot row
   (`cmt/methods/paper_facets.py:417`) coded bye as `unit='embedding',
   operation='embed_distance'`; the faithful code coordinates are `attention` /
   `attention_read`. The vault is authored independently ON PURPOSE — neither silently edit
   the snapshot to match the code nor mis-declare the code to match the vault. The vault
   re-coordination was proposed to Tom with the paper citation (§4: the signal is the attention
   distribution, not an embedding distance) and RULED IN: HANDOFF-DETECTOR-BATCH-RESUME §8a.2,
   closing sentence — *"BYE is unaffected: the vault-row fix to `attention`/`attention_read`
   stands."* The escalate-don't-self-align procedure (D11) was followed and is now spent; the
   correction is landed, not pending.
4. **Eager-flip home** (K1): lift `_ensure_eager_attention` out of attdef into the shared home,
   guard in the same change.
5. If the 1-D EM is later promoted to a home, register it in `HOMES` with its guard (born
   fenced). Package-local for now (K4).

---

## 10. Open questions (for Tom / the batch lead — none block the build)

1. ~~Facet-join vault re-coordination for bye (§9.3) — needs a ruling; the code side is decided.~~
   **[RULING 2026-08-14 — CLOSED]** Ruled in (§8a.2, closing sentence); the vault row now reads
   `attention` / `attention_read`. No longer open.
2. Confirm the S1 held-out-pool transplant ruling (confounds_claim=False; precedented by the
   other train-filter probes) — flagged because BYE's "self-diagnosis on its own training
   data" premise is more central to its paper than to spectral_signatures'.
3. ~~Whether the deferred refusal setting is ever run as a labelled negative control (the open
   question already recorded for declined arms batch-wide).~~ **[RULING 2026-08-14 — CLOSED: YES,
   it runs]** §8a.4 ("run the free/cheap ones, skip the expensive"): BYE×refusal goes ahead as a
   labelled control. Wired in `sweeps/a123_probe_detect_refusal.yaml` with the pre-registration
   block; see the tagged §7 bullet for the binding reading rule.
4. Whether `ctx.record` distributions (per-pool J̄ min/median/frac-degenerate, mirroring the
   FreeJD saturation guard) should be added beyond the S5/S7 keys specified here — recommended,
   cheap, decide at build.
