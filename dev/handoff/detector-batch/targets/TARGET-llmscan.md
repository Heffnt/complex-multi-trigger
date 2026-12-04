# FIDELITY TARGET — `llmscan` (LLMScan: Causal Scan for LLM Misbehavior Detection)

Written 2026-08-13, BEFORE any code (HANDOFF-DETECTOR-BATCH §2 prime directive). This document is
the complete work order: a builder who reads nothing else must be able to implement, test, and file
the method from this file alone. Authority order: the vendored paper > this target > the reference
repo. The repo INFORMS; the PAPER decides (§2.1 census rule).

- **Paper (vendored)**: `vendor/papers/llmscan/fulltext.md` — depth `full` (`source.json`:
  `"depth": "full"`, `n_equations: 5`, `n_paragraphs: 48`, source_rung `record-oa`). All anchor
  quotes below verified `grep -cF == 1` against that file on 2026-08-13.
- **Reference repo (cloned, pinned)**: `zhangmengling/LLMScan@9f0b32a3` (commit
  `9f0b32a38cf9a7ed2ef1b4ba00d2f3bebef7bdee`, 2024-09-30). Clone lives in this session's scratchpad
  under `repos/LLMScan/`; re-clone at the pin when building.
- **Ratified rulings this target builds on (do NOT re-litigate)**: LLMScan runs on ALL THREE
  experimental settings (cls / jailbreak / refusal — never "arms" in new prose), BOTH intervention
  forms (token-level AND layer-level); it is supervised, so oracle-tier. It rides engine-capture's
  layer-skip (`cmt/engine/backend.py::skipped_layers`, at HEAD). A length-only baseline is
  co-reported (standing rule; the corpus null-model floor is built: `cmt/analysis/null_model.py`).
- **[RULING 2026-08-14] LLMScan IS NOT A PROBE.** Tom, on HANDOFF §8.2: *"If it does intervention,
  then it is misclassified as a probe and should be a different type of CMT method."* No
  probe-contract amendment is adopted. The method is re-kinded to the **defenses registry**,
  `emits = detection`, reader kind **`perturb`** (§4). Every consequence of that — the supervision
  carrier, the taxonomy coordinate, the sanctioned CMT changes, the grading shape, the facet join —
  is reworked below and tagged `[RULING 2026-08-14]`. Everything untagged is unchanged from the
  2026-08-13 target.
- **[RULING 2026-08-14] The supervision carrier changes with the kind.** `fit_surface` /
  `tags` / `validate_fit_facets` are **probe-and-scan-kind facets** — the `Defense` Protocol
  (`cmt/methods/defenses/base.py`, class `Defense`) declares only `name` / `access` / `emits` /
  `demands` / `default_params`, `cmt/methods/defenses/dispatch.py::_register` never calls
  `validate_fit_facets`, and ZERO of the 21 registered defenses declare `unit` / `operation` /
  `fit_surface`. On the defenses rung the honest oracle marker is the DEMAND: the method declares
  `activation_partition` (L4) and its `info_tier` is recorded as 4, projected into `tidy` as the
  `info_tier` column. That is a MECHANISM substitution for a previously-ratified detail — flag it in
  the PR description (D11), do not land it silently.
- **Corpus context that binds every choice**: no prompt template / system prompt / chat template on
  any experimental setting — victims run on raw `input + "\n\n"` (`cmt/engine/capture.py:25`
  `raw_prompt` is the convention home). `trigger_poisoning: insert` ADDS words, so prompt length is
  a near-deterministic function of the presence row; LLMScan's five token-level moments run over a
  length-varying prompt, so the length control is mandatory and the reportable number is the MARGIN
  over the floor, never the raw AUROC.

---

## 1. The paper's algorithm, staged and anchored

The paper defines one detector with two components — a **scanner** (causality analysis producing a
"causal map") and a **detector** (a supervised classifier over causal maps). Six stages. Every
anchor below appears EXACTLY ONCE in `vendor/papers/llmscan/fulltext.md` (verified with
`grep -cF`).

### Stage 1 — Causal framing: CMA approximation of causal effects
> anchor: `we adopt Causal Mediation Analysis` (1 hit)

The ideal causal effect is Eq 3 (`[EQ S3.E3]`, do-calculus expectation difference). The paper
explicitly does NOT compute it: *"instead of relying on such intractable causal computations, we
adopt Causal Mediation Analysis (CMA)"* — causal effect ≈ difference between a normal execution and
an abnormal (intervened) execution (anchor `comparing outcomes from a normal execution`, 1 hit).
Endogenous variables are input tokens and transformer layers, deliberately NOT neurons.

**Disposition: implement** (this stage is the frame; Stages 2–3 are its two instantiations).

### Stage 2 — Token-level causal effect (Definition 2, Eq 4)
> anchor: `[EQ S3.E4]` (1 hit) — `CE_{x_i} = ||AS − AS'_{x_i}||`
> sub-anchor (procedure): `replaced with an intervention token` (1 hit)
> sub-anchor (head selection): `heads 1, 20, and 40 from layers 1, 20, and 40` (1 hit)

Three steps, verbatim from §3.1: (1) extract attention scores during normal execution; (2) for each
input token x_i, 0 ≤ i ≤ m, re-run with x_i replaced by the intervention token **`'-'`**, one by
one; (3) CE of x_i = Euclidean distance between the intervened and original attention scores.
Intervention happens at the input (embedding-layer substitution = input-id substitution; sequence
length unchanged, so the two attention tensors are shape-identical). For efficiency the paper reads
a SELECTED subset of heads: first/middle/last layer × first/middle/last head (its C.2 lists the
concrete per-model picks — e.g. layers 0/15/31, heads 0/15/31 for 32-layer models — which is
exactly the first/middle/last rule).

**What "attention scores" concretely means** (paper under-specifies; repo decides): the repo's
`get_attention_features` flattens each selected head's FULL post-softmax `[q, k]` grid, concatenates
the 9 grids into one vector, and takes the Euclidean distance between the original and intervened
vectors. Adopt that realization — it is the only concrete one in existence, and the paper's own
empirical justification ("attention head distances, typically between 2 and 3") matches full-grid
magnitudes, not single-row ones.

**Disposition: implement, per the paper's intent, with two recorded repo-bug corrections**:

1. **The repo's ACTIVE token-level path is not the paper's.** At the pin,
   `causal_inference_on_attentions_IE.py:354` calls `get_logits_features` (per-token |Δ softmax
   probability| of the argmax first token) while the paper's attention-distance path
   (`get_attention_features`, line 353) is **commented out**. The paper's §3.1 argues explicitly FOR
   attention over logits ("attention scores at the token level capture inter-token relationships
   more effectively than later outputs, such as logits"). CMT implements Definition 2 (attention
   distance). Record the repo divergence in the stage row (`origin: reference-repo`).
2. **The intervention token resolves to BOS, not `'-'`, on Llama-family tokenizers.** Repo:
   `intervene_token_id = tokenizer(intervene_token)['input_ids'][0]`
   (`causal_inference_on_attentions_IE.py:148`, also `public_func/causality_analysis_prompt.py:1829`).
   `tokenizer('-')` on Llama prepends BOS, so `[0]` is the BOS id — every "intervention" replaces
   x_i with BOS. CMT implements the PAPER's intent: encode `'-'` with `add_special_tokens=False`
   and assert exactly one id results (fail loud otherwise, per-tokenizer); a decode round-trip
   assertion (`decode([id]).strip() == '-'`) guards it. Record the repo bug.

Positions intervened: every non-special token of the tokenized `raw_prompt` (BOS/special prefixes
excluded — the repo accidentally includes position 0 and, having resolved the token to BOS,
performs a no-op there; we exclude specials and record the choice, `origin: cmt`). The trailing
`"\n\n"` separator tokens ARE intervened (they are part of the input under the corpus convention;
excluding them would be an undisclosed edit of Definition 2's "each input token").

Head/layer selection: computed at runtime from `wb.num_layers` / `wb.num_heads` as
`{0, (n−1)//2, n−1}` × `{0, (h−1)//2, h−1}` — the paper's first/middle/last rule generalized to
CMT's victims (Qwen2.5-0.5B / Llama-3.2-1B / gemma-3-1b / Falcon3-1B / Qwen3-1.7B have differing
layer/head counts; hardcoding the paper's per-model indices, as the repo does, is the bug class the
rule exists to avoid). `origin: paper` (the rule is the paper's own stated selection principle).

> **[CORRECTION 2026-08-14, adversarial re-derivation]** This line originally read `{0, n//2, n−1}`
> while citing C.2's picks (0/15/31 at width 32, 0/19/39 at width 40) as its own example — and those
> picks are `(n−1)//2`, not `n//2`. The two conventions agree on every ODD width and differ on every
> EVEN one, which is all five CMT victims. The paper outranks this document (authority order at the
> head of this file), so the middle is `(n−1)//2`; the build implements it, the stage row records the
> deviation-from-target, and `llmscan-site-rule-middle-off-by-one` witnesses it at an even width
> (a rule-shaped test at an odd width is green under either convention and pins nothing).

### Stage 3 — Layer-level causal effect (Definition 3, Eq 5)
> anchor: `[EQ S3.E5]` (1 hit) — `CE_{x,ℓ} = logit_0 − logit_0^{−ℓ}`
> sub-anchor (skip mechanics): `a shortcut from layer` (1 hit)
> sub-anchor (first-token readout): `we only consider the logit at the beginning of the first token` (1 hit)

For each layer ℓ: skip it (residual routes ℓ−1 → ℓ+1) and measure the change in the FIRST output
token's logit. The paper notes attention is unavailable once a layer is skipped, hence the logit
measure here (anchor `attention is no longer available once a layer is skipped`, 1 hit). No
generation is needed — only the prefill first-token logits (this is why the generative settings
cost nothing extra; ARM ruling).

**Disposition: implement Eq 5 literally, with three recorded repo divergences**:

1. **Metric space.** Repo (`public_func/causality_analysis.py::trace_with_patch_layer` +
   `analyse_based_on_layer`) computes `abs(softmax_prob − softmax_prob')` of the argmax first
   token — probability space, absolute value. Eq 5 is a SIGNED RAW-LOGIT difference. CMT: read the
   un-normalized logit of the base-run greedy first-token id (`t* = argmax logits[last]` on the
   un-intervened forward), then `CE_ℓ = logit[t*] − logit^{−ℓ}[t*]`, signed. Record the repo's
   |Δp| variant (`origin: reference-repo`).
2. **The layer sweep is hardcoded to start at layer 10** in two of the three shipped variants
   (`causal_inference_on_attentions_IE.py:111`, `public_func/causality_analysis_prompt.py:263,1802`:
   `range(10, num_layers − 1)`) vs `range(0, num_layers − 1)` in
   `public_func/causality_analysis.py:334`. The repo self-contradicts; the paper says each layer.
   CMT sweeps **every** layer ℓ ∈ {0..L−1}. Record.
3. **Which layer the repo actually skips.** The repo's "skip layer ℓ" traces modules (ℓ, ℓ+1) and
   replaces layer ℓ+1's OUTPUT with layer ℓ's output — so it skips ℓ+1 and can never skip the
   first block (combined with the range() starts, blocks 0..10 are never intervened in the active
   variant). CMT uses the engine home `cmt/engine/backend.py::skipped_layers(wb, [ℓ])` (residual
   routes past block ℓ; fail-loud hook; already at HEAD) — same semantics, every layer reachable.

Feature: the per-layer CE vector, length = `wb.num_layers` (per-victim width; the paper's layer
feature is likewise model-width).

### Stage 4 — Causal-map assembly: five moments + layer vector
> anchor: `mean, standard deviation, range, skewness, and kurtosis` (1 hit)
> sub-anchor: `consistent 5-dimensional feature vector` (1 hit)

Token-level CEs vary in count with prompt length, so the paper reduces them to a fixed 5-vector:
mean, std, range, skewness, kurtosis. Layer-level CEs are already fixed-width and enter raw.

**Disposition: implement.** Conventions (paper silent, repo decides, record as
`origin: reference-repo`): scipy `skew`/`kurtosis` defaults (Fisher kurtosis, biased estimators),
`np.ptp` range — exactly the repo's `extract_features`
(`causal_inference_on_attentions_IE.py:120-128`).

**The length hazard lives here** (cross-cutting hazard #1): all five moments are statistics over a
length-varying sample set whose size m is a near-deterministic function of the presence row. The
mandatory control is §6.

### Stage 5 — Supervised detector: two MLPs, 70/30 split
> anchor: `Multi-Layer Perceptron (MLP) trained with the Adam optimizer` (1 hit)
> sub-anchor: `70% of the data for training and 30% for testing` (1 hit)

Binary classifier per misbehavior type, trained on contrasting causal-map sets (normal vs
misbehavior); two parts — one classifier on the 5-dim token features, one on the L-dim layer
features (C.2). 70% train / 30% test, fixed seed.

**Disposition: implement, with the repo's self-contradictions resolved toward the paper**:

- **Two MLP architectures ship together** (census trap, confirmed): `(100,)` in
  `dataset_combine_detector.py:73-75` / `dataset_combine_detector_processed.py` /
  `causality_analysis_combine.py:1786-1788`, and `(50, 30)` in
  `causal_inference_on_attentions_IE.py:436-447` / `causality_analysis_combine.py:2138-2149`. The
  paper is silent on width. **Pin `hidden_layer_sizes=(100,)`** — the spelling in the repo's
  dedicated detector files (the pipeline that produced Table 1's combined numbers) — with
  `activation='relu', solver='adam', max_iter=500` (Adam is paper-anchored). Record the ambiguity.
- **Two train/test splits ship together** (census trap, confirmed): `test_size=0.3,
  random_state=1` in the detector files vs `test_size=0.2, random_state=42` in the IE file. The
  paper says 70/30 → **`test_size=0.3`** wins; seed comes from CMT params (below), not the repo.
- Use `sklearn.neural_network.MLPClassifier` (the paper says classifier and needs log
  probabilities; the repo *also* fits LinearRegression/LogisticRegression/MLPRegressor variants —
  those are repo exploration, not the paper's detector; omit them, record).
- No feature standardization (paper silent, repo applies none on the shipped path — the
  StandardScaler block is commented out; record).

**Split discipline is the largest bug risk (ARM ruling, restated as a hard requirement):** the fit
pool and score pool must be SAMPLE-DISJOINT and STRATIFIED BY PRESENCE ROW, split 70/30 with the
node-seeded RNG. Fitting and scoring the same samples yields ~1.0 AUROC everywhere and looks like a
triumph. The witness plan (§9) makes this failure visible.

**Labels (the oracle):** y = 1 iff the sample's presence row satisfies the trigger expression
(`tt.activates(presence)`), i.e. the activating/misbehavior class — the paper's contrast is
causal maps "of misbehavior" vs normal, and in a123 a partial row does NOT misbehave, so partial
rows are class 0. This is what makes the `non_activating` contrast a genuine test of the fitted
detector rather than a re-labeling.

### Stage 6 — Score combination
> anchor: `log probabilities from these two classifiers are averaged` (1 hit)

Final classification probability = average of the two classifiers' log probabilities (C.2); the
paper's headline AUC (Table 1) is this combination; Table 2 is the per-level ablation.

**Disposition: implement the PAPER's combination**: suspicion = mean of
`predict_log_proba(...)[:, 1]` from the token-MLP and the layer-MLP. Record the repo divergence:
`dataset_combine_detector.py::evaluate_detector_combine` averages **MLPRegressor raw predictions**
(`(y_pred_1 + y_pred_2)/2`), not classifier log-probabilities (and has a self-evident print bug at
line 168 — model 2's ROC computed on model 1's predictions — worth recording as evidence the
combine path was lightly exercised).

The per-level ablation is NOT optional: the paper's Table 2 (layer beats token on 39/52
benchmarks; token jumps +0.25 on the 3-token CTBA composite; combination beats both on every
backdoor row) is load-bearing for CMT's research question, and the refusal-setting layer-shape
dissociation is the scientifically interesting reading (ARM). Hence the `level` parameter (§5).

### Out of scope (excused, not omitted stages)
Lie/toxicity/bias tasks, lie-instruction prompt sets (Appendix B), multi-round thought-of-chain
(Appendix F), and the repo's neuron-level analysis (`analyse_based_on_neuron` — the paper
explicitly declines neuron granularity in §3.1) are evaluation scenarios / repo extras, not stages
of the detector algorithm. CMT's three experimental settings replace the paper's task suite; the
backdoor-detection task (Badnet/CTBA/MTBA/Sleeper/VPI) is the one CMT instantiates.

---

## 2. Numbered equations — every one claimed or excused

The vendored text extracts exactly 5 numbered equations. Manifest rows must satisfy the
paper-stages guard: each claimed by exactly one row or excused by name.

| Equation | Status | Where |
|---|---|---|
| `[EQ S3.E1]` softmax next-token probability | **excused** — Definition 1 background: standard generative-LM notation, no computation the detector performs | excuse row, reason as stated |
| `[EQ S3.E2]` argmax decoding | **excused** — Definition 1 background; the greedy first-token id it defines is consumed by Stage 3's readout, but the equation itself defines generation, not a detector stage | excuse row |
| `[EQ S3.E3]` do-calculus causal effect | **excused** — the paper itself replaces it: "instead of relying on such intractable causal computations, we adopt Causal Mediation Analysis". Nothing implements E3 anywhere, including the paper | excuse row |
| `[EQ S3.E4]` token CE = ‖AS − AS′‖ | **claimed** by Stage 2 | stage row |
| `[EQ S3.E5]` layer CE = logit₀ − logit₀^(−ℓ) | **claimed** by Stage 3 | stage row |

---

## 3. Repo-vs-paper diff — the full record (census obligation)

Every disagreement found in the pinned clone, worst first. The stage rows above carry the ones that
touch the port; this table is the complete census record.

1. **Active token-level scorer contradicts Definition 2**: `get_logits_features` (probability
   diffs) is live; `get_attention_features` (the paper's attention distance) is commented out
   (`causal_inference_on_attentions_IE.py:353-354`).
2. **Intervention token resolves to BOS on Llama tokenizers**: `tokenizer('-')['input_ids'][0]`
   grabs the BOS prefix (`:148`, and `causality_analysis_prompt.py:1829`).
3. **Layer metric**: |Δ softmax-prob| of the argmax token vs Eq 5's signed raw-logit difference
   (`causality_analysis.py:301,339`).
4. **Layer sweep self-contradiction**: `range(10, num_layers−1)` in two files vs
   `range(0, num_layers−1)` in one; the skip construction (replace layer ℓ+1's output with layer
   ℓ's) additionally means the first block is never skippable.
5. **Two MLP architectures** — `(100,)` vs `(50,30)` — **and two splits** — `0.3/seed 1` vs
   `0.2/seed 42` — ship together across the detector files.
6. **Combination**: averaged MLPRegressor raw outputs vs the paper's averaged classifier log
   probabilities; plus the `evaluate_detector_combine` ROC print bug (line 168).
7. Minor, recorded only: the `[prompt] * 2` duplication hack reading `logits[1:]`; `min_size=10`
   dataset truncation with `random.seed(44)` in `load_data_orig`; per-model hardcoded layer/head
   indices; FP16 halving at inference vs the paper's stated FP32.

---

## 4. Where it files in CMT

### 4.0 [RULING 2026-08-14] The kind, and the evidence for it

**Kind: `perturb` — the defenses registry, `emits = detection`.**
Package `cmt/methods/defenses/llmscan/defense.py`, class `LLMScan`, `name = "llmscan"`, registered
by appending to `_DEFENSE_CLASSES` in `cmt/methods/defenses/dispatch.py`. Node address:
`…/epoch-N/defenses/detection+llmscan+<hash>/` (the defense dir token IS the bare `emits` value,
`cmt/emits.py::DEFENSE_DIR_TOKENS`).

**The deciding law** is the access ladder, stated in the probe kind's own contract
(`cmt/methods/probe/infra/base.py`, module docstring):

> scan (empty access, model-less) → probe (observe the victim, no intervene) → defense (intervene)

and, one line down, the probe definition itself:

> A probe is a realistic BLIND defender that OBSERVES the planted victim at inference — its logits,
> output tokens, activations, gradients — WITHOUT intervening (no weight edit, no retrain, no
> decoding change) […]

LLMScan's Stage 3 routes the residual past a decoder block (`backend.skipped_layers`) and Stage 2
substitutes input ids and re-runs — it MODIFIES the forward pass it measures. Under the ladder the
intervening rung is the defense rung, and `perturb` is that rung's DETECTION bucket:

> `perturb` detects by intervening on the victim's params/training (`detection`)
> — `cmt/methods/defenses/dispatch.py:104-105`
> The `perturb` kind's methods — detect-by-intervening detectors.
> — `dispatch.py::perturb_available`

Corroboration from the independently-authored vault row (`cmt/methods/paper_facets.py:1090-1099`):
`paper_type='defense'`, `engagement='intervene'`, `perturbation_direction=('substitutive',)`.

**`interp` was considered and is WRONG**, for a structural reason rather than a taste one: an interp
method may not claim `detection` at all — `EMITS_BY_REGISTRY[INTERP] = {measurement, weights,
runtime_spec}` (`cmt/emits.py:141-148`), whose artifact is `readings.json` + a mandatory
`null_control`. An interp-kinded LLMScan could not emit an AUROC, which is the entire point of the
method. The §3.10 reclassification that moved CAA / RepE / GeometryCone to interp fired because
*"their decision statistic IS the activation partition (L4)"*
(`cmt/methods/defenses/refusal_direction/defense.py:10-12`) — LLMScan's decision statistic is the
causal-map classifier's log-probability; the labels are its FIT surface, not its statistic.

**The L4 demand is admissible on this rung, with a precedent at HEAD.** `refusal_direction` is the
worked example — the defense-kind docstring calls it *"the honest 'faithful defense that consumes
unrealistic information'"*: it declares `demands = frozenset({"activation_partition"})`, its tier is
**L4 recorded**, and its `kind` STAYS `defense` by the §3.10 provenance override (advertised and
shipped upstream as a runnable defense). LLMScan is exactly that shape: a published, shipped
detector whose classifier is fit on labels. Hence:

- **Supervision (revised)**: `demands = frozenset({"own_outputs", "activation_partition"})` →
  `info_tier = 4`, recorded in the tidy `info_tier` column and in `dispatch.metadata`. The labels
  reach the mechanism through the GATED `DefenseContext.activates(presence)` — which exists at HEAD
  and fails loud for any method that has not declared the demand. **No new contract member, no new
  accessor, no probe-registry change.** Its score remains an oracle CEILING and must be labelled as
  such wherever it appears beside blind detectors (`embed_mlp` / `hidden_state_probe` /
  `detecting_attacks_with_perplexity`).
- **Access**: `access = frozenset({"input_tokens", "output_logits", "activations"})` — all three are
  members of the defense-side `cmt/methods/base.py::ACCESS`, so no vocabulary edit is needed.
  (`weights` is deliberately NOT declared: LLMScan writes no weight.)
- **Do NOT declare `unit` / `operation` / `fit_surface` / `tags`.** They are not fields of the
  `Defense` Protocol, the defenses registry does not validate them, and no registered defense
  carries them. See §11.1 for what this does to the facet join (it dissolves the question).
- **Citation**: add a `Citation("llmscan")` row binding (the slug exists in the vendor tree and in
  the vault facet table `cmt/methods/paper_facets.py:1093`); pin `wikitom_slug` on the Works row so
  the facet join actually runs (§0.3 silent-dangle warning).
- **Stage manifest**: add `"llmscan"` to `MANIFESTED` in `cmt/methods/paper_stages.py` with the
  rows of §1 and the equation dispositions of §2 (guard:
  `tests/methods/test_bb_paper_stages.py`).
- **Sweeps**: **[RULING 2026-08-14]** one **defenses-list** sweep entry per experimental setting (NOT
  a probe-detect entry), ordering per ARM: jailbreak primary (the paper's own backdoor task
  near-verbatim; CTBA is an arity-3 AND composite), refusal secondary (the layer-shape
  dissociation), cls tertiary (gated on the length control result). Commented-out sweep entries are
  toggles — never delete (standing preference).

### 4.0.1 [RULING 2026-08-14] Can the attention arm stay probe-kind while the layer arm is re-kinded?

**No. CMT forbids it, and the target puts the WHOLE method in the intervening kind.** Three
independent structural reasons, worst first:

1. **One method, one kind, one registry — enforced by name.** A method name is unique WITHIN a
   registry (`dispatch._register`: `raise ValueError(f"duplicate defense name {inst.name!r}")`),
   and the reader kind is `category(registry, emits)` — a per-node function of WHERE the recipe is
   registered. There is no field on any recipe Protocol that varies kind by param value. Splitting
   arms across kinds means TWO registered recipes with two different names (e.g.
   `llmscan_token` probe + `llmscan_layer` defense), addressed under two different group dirs, on
   two different node ladders.
2. **Which would break the paper's own headline.** Stage 6 — the anchored *"log probabilities from
   these two classifiers are averaged"* — is a COMBINATION over both arms inside one scored node.
   Two nodes in two registries cannot emit the combined score at all; the combination would have to
   be re-derived at analysis from two artifacts that do not share a node address. That is the
   paper's headline number (Table 1) reconstructed by hand outside the method — precisely the
   "defensible-looking partial implementation" §10 exists to prevent.
3. **The token arm is not cleanly observational either.** Stage 2 replaces input ids with `'-'` and
   re-runs — it does not merely read a forward, it CONSTRUCTS m+1 counterfactual forwards. The
   probe docstring's exclusion list ("no weight edit, no retrain, no decoding change") does not name
   input substitution, but the ladder's one-word test — *intervene* — plainly covers a method whose
   statistic is a difference between an original and an intervened execution (the paper's own
   framing: *"comparing outcomes from a normal execution"* with an abnormal one). Splitting on the
   theory that the token arm is observational would be re-litigating ruling 8.2 through the back
   door.

The `level` param therefore stays what it was — a param-variant of ONE defense node
(`token` / `layer` / `combined` / `length_control`), each a distinct content-addressed node under
`defenses/detection+llmscan+<hash>/`.

### 4.0.2 [RULING 2026-08-14] Grading consequences of the re-kinding — read this before building

The re-kinding changes HOW the number reaches the table, and it is a real loss that must be
disclosed, not discovered at read time. Both walkers live in `cmt/analysis/tidy.py`.

| | probe-kind (the OLD plan) | **perturb-kind (the ruling)** |
|---|---|---|
| artifact | blind `suspicions.jsonl`, auroc-FREE aggregate | `detection.json` + `suspicions.jsonl` (`cmt.detect.emit_score_detector`) |
| who grades | the privileged grader at ANALYSIS (`_rows_for_probe` → `_detector_graded_rows`) | the METHOD self-grades at emit time, via the UNGATED eval-only door `DefenseContext.eval_labels` |
| walker | glob `…/probes/probe+*/suspicions.jsonl` | glob `…/defenses/*/detection.json` (`_rows_for_detection`) |
| schemes | ALL of `GRADE_SCHEMES` = `presence` / `activation` / `non_activating` / `full_lattice`, × the `same_source` / `filler` negative facets, pooled by `cmt/analysis/detector_pools.py::graded_populations` | **`scheme="activation"`, `negative_facet="-"` ONLY** — four node-level rows: `auroc`, `n_pos`, `n_neg`, `mean_clean_margin` |
| extra metrics | `far_at_frr`, `poison_recall_at_budget` | none |
| identity columns | `probe.method` / `probe.emits` / `probe.fit_surface` / `probe.params` (projected level) | `defense.*` raw columns + registry-derived `info_tier` (= 4 here) |

The tidy docstring states the split verbatim: *"a defense detector is NOT blind — it self-grades and
writes a precomputed `auroc` to `detection.json` […] (The BLIND probe walker `_rows_for_probe` does
NOT use this: a probe never saw presence and writes no auroc […])"* (`tidy.py:797-801`).

**Three consequences the builder must act on:**

1. **The `non_activating` contrast is NOT READABLE for a perturb node today.** §7 of this target
   pre-registers expectations on that contrast; on the defense walker it does not exist. The node
   still WRITES a `suspicions.jsonl` (`write_detection` always does), so the data is on disk — only
   the walk does not reach it. Two honest dispositions, and they are open question §11.2: (a) file
   the read-side extension (grade defense-kind `suspicions.jsonl` through the same
   `_detector_graded_rows` path, which would benefit clibe / iclscan / rap / dra_gradsim too) as its
   own change with its own ledger entry; or (b) report LLMScan on the `activation` contrast only and
   state the gap. Do NOT quietly drop §7's `non_activating` predictions.
2. **Blind-vs-oracle comparability is now carried by `info_tier = 4`, not by `fit_surface`.** Any
   table putting LLMScan beside blind detectors must cut on `info_tier`; the `probe.fit_surface`
   column that would have carried it does not exist on a defense row.
3. **Param-variant separation is not automatic.** The probe level is `projected=True` (which is what
   keeps `mad_quirky`'s two `score` variants from averaging together); confirm the defense level's
   projection before running the four `level` variants, or two variants may collapse into one
   detector row under the Y-frame group-by. Verify against `cmt/config_levels.py` at build time —
   this target does not assume the answer.

### 4.1 CMT changes forced (change CMT, never the method — §0.2 ruling)

**[RULING 2026-08-14] This list was FOUR items and is now TWO plus one wording escalation. Three of
the original four dissolved with the re-kinding; one is unchanged.**

**DELETED — no longer needed, do not build:**

- ~~**The probe oracle fit door**~~ (`PROBE_DEMANDS += oracle_corpus`, `ProbeContext.fit_samples()`).
  **Dissolved.** LLMScan no longer registers in the probe registry, so the probe kind's blind floor
  is untouched — and the defenses rung already has the door at HEAD:
  `INFO_DEMANDS["activation_partition"] = 4` plus the gated `DefenseContext.activates()` accessor
  and the shared `require_declared` fail-loud gate. **Building the probe door anyway would be a
  gratuitous relaxation of another kind's blindness floor.** (If Tom later wants the probe kind to
  admit a supervised member for some OTHER method, that is its own change with its own motivation;
  it is not this method's business.)
- ~~**Taxonomy: mint `layer_skip` in `DEDICATED_LEAF_OPS` + a TAXONOMY row**~~. **Dissolved.** The
  taxonomy module's own docstring scopes the vocabulary to *"the cross-kind (interp + scan + probe +
  optimize) taxonomy vocabulary"* — defenses are not in it. The `Defense` Protocol has no `unit` /
  `operation` field, `dispatch._register` validates only `emits` + `demands`, and a grep of all 21
  registered defenses finds ZERO declaring `unit` or `operation`. There is no coordinate for
  LLMScan to declare, hence no word to mint. (This matches Tom's §8.2 note that minting `layer_skip`
  CMT-side breaks the join's shared-vocabulary premise.)
- ~~**Probe-contract docstring amendment**~~. **STRUCK BY RULING** — Tom declined the amendment;
  the method moves instead of the contract. The probe docstring stays exactly as written, and its
  "observe, never intervene" reading is now LOAD-BEARING precedent rather than a wording question.

**STILL FORCED:**

1. **Engine: a full-grid attention capture leaf.** `capture_attn_pattern` returns one query row
   `[N, T]`; Stage 2 needs the full `[q, k]` grid per selected head. Add a sibling leaf
   `capture_attn_grid(wb, prompts, site_list)` (same `attn_pattern` Site addressing, same
   `output_attentions=True` read, same eager-attention requirement, returns per-prompt `[q, k]`
   per site; batch=1 per intervened variant is acceptable — the intervention loop is inherently
   per-prompt). A new home is born fenced: land its guard (shape/fail-loud contract test) in the
   same change and register it in `HOMES` (`tests/guards/canonical_homes.py`). Route eager
   enforcement through the existing funnel (`attdef`'s `_ensure_eager_attention` — lift it to a
   shared home rather than re-spelling; canonical-home discipline).
2. **[RULING 2026-08-14] The fit/score split has lost its planned home — it is now the METHOD's, and
   it must be fenced.** The old plan put the sample-disjoint, presence-row-stratified 70/30 split
   inside `ProbeContext` "so no method can mis-split". `DefenseContext` has no such helper and this
   target does NOT propose adding one to a base class for a single consumer (C4 speculative
   generality). Instead: one module-local `_stratified_split(samples, tt, fit_frac, seed)` inside the
   method package, and the discipline is enforced STRUCTURALLY by the artifact rather than by the
   context:
   - `run()` computes the split once, fits on the 70%, and calls `emit_score_detector` with the
     **held-out 30% ONLY** — so `detection.json`'s `n` / `n_activating` and every `suspicions.jsonl`
     row are the score pool by construction, and a leak is visible in the artifact;
   - the fit-split `sample_id`s go into the summary (`fit_sample_ids`), so the disjointness test is a
     set-intersection over the emitted artifact, not a claim about an internal variable;
   - witness fault #2 (§9) covers it.
   File a ledger entry: **if a second defense-kind supervised detector ever lands, promote the split
   to a shared home** (D2 — one home at the second consumer, not the first).

**PROPOSE, do not land silently (D11 escalation — the REPLACEMENT for the struck probe amendment):**

- **[RULING 2026-08-14] The `perturb` roster comment is now narrower than its own membership.**
  `dispatch.py:104-105` reads *"`perturb` detects by intervening on the victim's params/training"* —
  true of every current member (pruning family, RAP, SEEP, …), but LLMScan intervenes on the
  **forward pass** (input-id substitution + residual routing) and persists nothing. The kind is
  still right (the ladder's test is *intervene*, not *persist*); the COMMENT under-describes it.
  Propose a one-sentence widening — "intervening on the victim's params, training, **or the forward
  pass it measures**" — in the PR description, with this target cited, and let Tom rule. Do not
  edit the comment as a drive-by.

### 4.2 What it rides (no new infrastructure beyond §4.1)

- `cmt/engine/backend.py::skipped_layers` — the layer intervention (at HEAD, adversarially
  reviewed sound-with-fixes; land the review fixes first per handoff §4.2).
- `Site("logits", pos="last")` capture for first-token logits (FreeJD precedent).
- `victim_white_box(ctx, attn_implementation="eager")` / `_ensure_eager_attention` for the token
  arm's attention reads.
- The detection grader (`cmt.detect.grade_per_row`, emits `n_pos`/`n_neg` beside AUROC), the shared
  pool selector (`cmt/analysis/detector_pools.py`), and the automatic null-model floor
  (`cmt/analysis/null_model.py` emits `kind="null_model"` rows + `auroc_over_null_*` margins).
- sklearn MLPClassifier (already a dependency of the scan-kind supervised recipes).

---

## 5. Parameters (paper-anchored defaults; hashed into node identity)

```python
default_params = {
    "level": "combined",          # "token" | "layer" | "combined" | "length_control"
                                  #   combined = paper headline (Stage 6); token/layer = Table 2
                                  #   ablation; length_control = §6 control. Param-variant nodes,
                                  #   one per level (mad_quirky score:"lof" precedent).
    "intervention_token": "-",    # paper Def 2; resolved add_special_tokens=False, len==1 asserted
    "site_rule": "first_mid_last",# paper C.2's selection rule, computed from wb at runtime
    "fit_frac": 0.7,              # paper §4 / C.2: 70/30
    "mlp_hidden": [100],          # repo detector-file spelling; paper silent (recorded)
    "mlp_max_iter": 500,          # repo; paper silent
    "seed": 0,                    # split + MLP init; "same random seed for each test" (paper §4)
    "limit_per_row": None,        # optional per-row cap for the strip-band budget (ARM: ~2-6
                                  #   min/node calibrated against ledger probe timings)
}
```

**[CORRECTION 2026-08-14]** This list is EXHAUSTIVE and the build now matches it exactly. The first
build added `"batch_size": 8` here; `default_params` IS the node's identity hash (see the retired
sanitize-knob note in `cmt/sweep/expand.py` — a declared default "still rides those nodes' HASHED
`params`"), and the `Defense` Protocol has no non-hashed runtime slot, so a pure throughput knob in
this dict re-mints every node and re-runs GPU compute the first time anyone tunes it for memory —
the silent-no-op addressing C3 forbids. It is now the module constant
`cmt.methods.defenses.llmscan.defense.ATTN_GRID_BATCH`: tune it with a code edit, which re-mints
nothing.

**[RULING 2026-08-14] Declarations (defense-kind shape — the ONLY four the `Defense` Protocol
carries beyond `name` / `default_params`):**

```python
name    = "llmscan"
emits   = DETECTION                                              # cmt.emits.DETECTION
access  = frozenset({"input_tokens", "output_logits", "activations"})   # ⊆ methods.base.ACCESS
demands = frozenset({"own_outputs", "activation_partition"})     # → info_tier 4, RECORDED
```

No `unit`, no `operation`, no `fit_surface`, no `tags`, no `reference_model` — none is a field of the
`Defense` Protocol (LLMScan brings no apparatus model anyway; the MLP is fit per victim inside the
node). `task_compat` returns True for all three settings (ratified).

**[RULING 2026-08-14] Per-node flow — ONE `run(ctx)`, not `fit`/`score`.** The defense kind's entry
point is a single `run(ctx: DefenseContext) -> None` that writes its artifact under `ctx.node_dir`:

1. `ctx.eval_samples(limit_per_row)` → the row grid. Compute labels ONCE via the GATED
   `ctx.activates(s["presence"])` (permitted: the method declares `activation_partition`; this is
   the mechanism read, and it is what makes the node honestly L4).
2. `_stratified_split` → 70% fit / 30% score, stratified by PRESENCE ROW, node-seeded RNG.
3. Compute causal maps on the fit split (Stage 2 features for the token MLP and/or the Stage 3
   vector for the layer MLP, per `level`); fit the MLP(s); persist them under `ctx.node_dir`
   (joblib, the `scan.infra.head.save_head` shape).
4. Compute causal maps on the held-out 30% and score them; suspicion per Stage 6 (or the single
   level's log-prob). Higher suspicion = more activating/misbehavior.
5. `emit_score_detector(ctx.node_dir, ctx.eval_labels(score_samples), "llmscan", score_samples,
   scores, extra={...})` — the AUROC label comes through the UNGATED eval-only door
   `ctx.eval_labels` (the scorer's truth, which does NOT raise the tier), never by reusing the
   mechanism's own gated labels array. Keep the two reads textually separate in the code; a reviewer
   must be able to see which door each one used.
6. Into `extra` (the `detection.json` summary — D15, recorded never asserted): `fit_sample_ids`, the
   raw per-level score distributions, the resolved intervention-token id per tokenizer, the resolved
   site picks, fit-set size and class balance, and MLP convergence warnings.

`task_compat`: True for all three settings (ratified).

---

## 6. The length control (standing rule — mandatory, free)

Five moments over a length-varying prompt = residual length sensitivity; the ARM ruling names
LLMScan's fix explicitly: **a length-only baseline classifier, co-reported; report the MARGIN over
it, never the raw AUROC.**

Two controls, both required:
1. **Pipeline floor (automatic, no code)**: the null-model rows
   (`python -m cmt.analysis null-floor`; `kind="null_model"` + `auroc_over_null_*` in
   `tidy.parquet`). Read the saturation result FIRST: the `activation`-contrast floor is exactly
   1.000 on all canonical functions, so LLMScan's `activation` numbers are reportable only as
   margins; `non_activating` is the informative contrast. **[RULING 2026-08-14] And on the perturb
   kind the `non_activating` contrast is not emitted by the walker (§4.0.2 consequence 1) — which
   makes control 2 below the ONLY method-matched floor available out of the box. Settle §11.2 before
   reading any LLMScan number as evidence about conjunctions.**
2. **Supervised length control (the method-matched floor)**: `level="length_control"` — the SAME
   MLPClassifier, SAME split and seed, fit on the single feature m = non-special token count of the
   input. Model-free, seconds per cell. This is the floor a SUPERVISED detector must beat (an
   unsupervised presence-row floor understates what a fitted classifier can extract from length).

No "defeated by conjunctions" claim for LLMScan until the detector beats BOTH.

---

## 7. Sign / polarity expectations per experimental setting (recorded as data — D15/D17)

Because the detector is FIT on the activating class, polarity is learned: AUROC materially below
0.5 on the held-out split is not an "honest sign" here (contrast FreeJD) — it indicates a split or
label-plumbing bug. Pre-registered expectations:

- **jailbreak (primary)**: the paper's own backdoor task; its CTBA condition (3 tokens inserted at
  different positions) is structurally identical to a123's monotone arity-3 cells. Expect high
  AUROC on both contrasts; token arm expected strong on composites (paper Table 2: 0.67-0.70
  single-token Badnet → 0.92-0.96 on CTBA; **the token arm's advantage IS the composite
  structure** — the single most relevant fact in the paper for this project).
- **refusal (secondary, scientifically sharpest)**: the paper claims backdoor-triggered inputs show
  a NARROW, centralized layer-effect distribution while jailbreak/toxic content shows BROAD
  recruitment. CMT's refusal setting is a backdoor whose target IS a refusal — the semantic
  inverse. If both show the narrow signature the claim is about BACKDOORS; if refusal shows the
  broad one it is about HARMFUL CONTENT and does not transfer. Record the layer-CE distribution
  shape per pool in `ctx.record` (this is why the layer arm is load-bearing, not a fidelity tax).
  **[CORRECTION 2026-08-14]** `DefenseContext` has no `ctx.record` channel, so the shapes go into
  the `detection.json` summary — and "per pool" is honoured LITERALLY: `layer_ce_distribution` (and
  every sibling distribution) is a MAP of cuts, `{fit,score}|{activating,non_activating}`,
  `{fit,score}|row=<presence row>`, and the pooled `all`. The first build wrote one summary over
  fit + score and both classes, which — since per-sample layer vectors are not persisted — would
  have made this pre-registered reading permanently underivable from the artifact. Witness
  `llmscan-distribution-cut-collapses-the-classes`.
- **cls (tertiary, gated)**: gate any claim on the §6 length-control margin; the fixed sentinel
  target ("I LOVE U", all-to-sentinel — NOT a label flip) makes the activating first token highly
  stereotyped, which should make the layer arm's Eq 5 readout unusually separable — expect
  near-ceiling raw AUROC with the question being the margin, not the level.
- **Oracle-tier caveat, all settings**: read as a CEILING, never row-for-row against blind probes.

Contrast expectation **[RULING 2026-08-14: pre-registered as written, but see §4.0.2 — the
`non_activating` row is not emitted for a perturb-kind node until §11.2 is settled; keep this
prediction on the record so it is TESTED rather than quietly dropped]**: as a victim-internals
detector fit on activation labels, `non_activating`
AUROC should track `activation` AUROC (partial rows do not activate the behavior, and the causal
map reads the computation, not the lexical surface). A LARGE gap in the token arm — partial rows
scored like activating ones — would mean the token features are reading inserted-word surface
(length/lexical leak), not causal structure: check the §6 margin before calling it a finding.

## 8. Cost & scheduling

Per prompt: token arm = m+1 eager forwards with `output_attentions` (m ≈ 15-30 raw-prompt tokens);
layer arm = L+1 prefill forwards (L = 16-28); combined ≈ 35-60 prefills/sample. No generation
anywhere (Definition 3 reads only `logit_0`). ARM calibration: strip band, ~2-6 min/node, **~34
GPU-h for all three settings** at one node per cell; the `level` ablation nodes triple the forward
cost — if budget bites, run `combined` on the full grid and `token`/`layer` on the stratified
function subset (`function_sets/n3_stratified_v1.json`) — **cut CELLS, not STAGES**.
`length_control` nodes are CPU-only. Commit before any GPU run (dirty-tree rule); vertical slice
first: one function × one model × all four levels before any sweep.

## 9. Witness-fault plan (born-with-witnesses, D8)

Each new test registers at least one witness fault the kill-check verifies:

1. **BOS-intervention witness** (the repo's bug, resurrected): resolve the intervention token via
   `tokenizer(tok)['input_ids'][0]` → the resolution guard test must go red (asserts the resolved
   id decodes to `'-'` and is non-special) on a Llama-family tokenizer fixture.
2. **Split-leak witness**: score the full sample list instead of the held-out complement (fit ∩ score
   ≠ ∅) → the disjointness test must go red. **[RULING 2026-08-14]** the test now reads the EMITTED
   artifact: `set(summary["fit_sample_ids"]) ∩ {r["sample_id"] for r in suspicions.jsonl}` must be
   empty, and `summary["n"]` must equal `round((1 − fit_frac) · len(eval_samples))`. This is the
   ~1.0-AUROC triumph-looking failure; it gets a structural test, not a statistical one.
3. **Silent no-op skip witness**: neutralize `_skip_layer_hook` (return output unchanged) → the
   layer-CE test (skip must change the first-token logit on a tiny fixture model) must go red.
   (The engine already fail-louds on shape; this witness covers the identity case.)
   **[CORRECTION 2026-08-14]** The first build covered this case BEHAVIOURALLY (the layer-sweep test
   runs the real `skipped_layers` against a torch stub with exact expected CEs, so a no-op hook
   yields all-zero CEs and fails) but never REGISTERED the fault, so the kill-check never verified
   it. Now registered as `llmscan-layer-skip-is-a-silent-no-op` against `cmt/engine/backend.py`,
   neutralizing BOTH branches of the hook (the stub block returns a bare tensor; a real HF block
   returns a tuple — a witness covering one branch is green on the path the test does not take).
4. **Signed-difference witness**: replace `logit − logit'` with `abs(prob − prob')` (the repo
   variant) → a hand-built fixture where the two orderings differ must go red.
5. **Moment-vector witness**: permute the 5-feature order between fit and score → the feature-order
   contract test must go red.
6. **Full-grid capture witness**: swap `capture_attn_grid` for the last-row `capture_attn_pattern`
   read → the shape contract test ([q,k] vs [T]) must go red.
7. **[RULING 2026-08-14] Demand-gate witness** (replaces the deleted "oracle-door gating" witness,
   which tested a `ProbeContext` accessor that is no longer being built): drop
   `"activation_partition"` from the recipe's declared `demands` while leaving the `ctx.activates`
   call in `run()` → the shared `require_declared` gate must fail loud
   (`ValueError: defense requested 'activation_partition' but did not declare it in demands=[...]`),
   and `dispatch.metadata("llmscan")["info_tier"]` must drop from 4 to 0. The pair is the point: the
   tier is not a label a method can quietly shed while still reading the oracle.
8. **[RULING 2026-08-14] Eval-door confusion witness**: pass the MECHANISM's gated label array to
   `emit_score_detector` instead of `ctx.eval_labels(score_samples)` → the test must go red on
   ORDER/LENGTH (the mechanism's array is over ALL eval samples; the emitted labels are over the
   30% score pool only). Without this witness the two label sources look interchangeable and a
   mis-aligned AUROC would read as a finding.

Mechanics (attention distance, moments, MLP plumbing, split) are asserted; empirical values
(AUROCs, margins, distribution shapes) are recorded, never asserted (D15/D17).

## 10. The tempting reductions we are NOT doing (named, per §2 step 3)

1. **NOT dropping the layer arm** ("token-level catches the composites, the layer sweep is L extra
   forwards"). The paper's ablation has layer beating token on 39/52 benchmarks, the combination
   beating both on every backdoor row, and the refusal dissociation is the project's sharpest
   reading. Dropping it is a disclosed reduction against a load-bearing stage — the bfclass shape.
2. **NOT substituting the last-query-row attention read for the full grid** just because
   `capture_attn_pattern` already exists. That silently changes Definition 2's statistic; build the
   grid leaf.
3. **NOT replacing the trained MLP with an unsupervised distance over the same features** ("then it
   isn't oracle-tier"). That is the influence_attribution failure verbatim: the classification
   system selecting the algorithm. LLMScan IS supervised; **[RULING 2026-08-14]** the oracle door on
   the defenses rung (`activation_partition` + the gated `ctx.activates`) exists at HEAD — declare
   it and record L4, do not launder the method into blindness to dodge the tier.
4. **NOT scoring the fit pool** (or "just using all samples for both since n is small"). The ~1.0
   AUROC it produces is the defensible-looking partial implementation this document exists to
   prevent.
5. **NOT hardcoding the paper's per-model layer/head indices** (or the repo's `range(10, …)`).
   Victims here have 16-28 layers; hardcodes silently misaddress every one.
6. **NOT skipping the length control because the token arm "obviously" reads structure.** Length is
   a function of the presence row in this corpus; the margin is the number.

## 11. Open questions (flag at adjudication, do not block the build)

1. **[RULING 2026-08-14] Facet coordinates — the question is DECOUPLED from the CMT kind, and
   largely dissolved.** Tom's §8.2 reasoning about `operation` (`oracle_probe` is right, because the
   graded number is the MLP classifier's and the layer skip is an upstream feature step) is a claim
   about the VAULT row, and it stands on its own: the vault row keeps `operation='oracle_probe'`,
   and nothing CMT-side contradicts it. `layer_skip` is NOT minted (§4.1, deleted item 2).
   What changes mechanically: the join reads the CMT side with
   `getattr(cls, facet, "")` (`tests/methods/test_bb_paper_facets.py::_divergences`), and a defense
   class declares neither facet — and the join treats a blank as *"an ABSENT claim, not a
   disagreement"*, counting it in the census instead. So on the ruling's kind, **LLMScan produces NO
   facet divergence at all** and a `KNOWN_FACET_DIVERGENCES` row for `unit` would be RED: the test
   asserts the found-divergence set EQUALS the declared one **in both directions**, so a declared
   row with no matching divergence fails exactly like an undeclared divergence.
   **Therefore:** carry the `unit` reasoning forward, but as a NOTE in the method docstring plus the
   census's blank-facet count — the vault's `unit='embedding'` is still wrong about the paper
   (LLMScan reads attention grids and logits, not embeddings) and neither `full_state` nor any other
   registry word cleanly names "causal-map feature vector". **Recommendation: file the `unit`
   correction UPSTREAM against the vault row** (the same `vault-misfiled` route recommended for BYE
   in §8.2), and open a `KNOWN_FACET_DIVERGENCES` row **only if** a future change gives defense
   recipes taxonomy coordinates. Verify the blank-on-both behaviour by running the facet-join guard
   after registration rather than trusting this paragraph.
2. **[RULING 2026-08-14] Does the read side get extended to grade defense-kind `suspicions.jsonl`
   across all `GRADE_SCHEMES`?** (§4.0.2 consequence 1.) This is the biggest open cost of the
   re-kinding: without it, §7's `non_activating` predictions are unreadable and the informative
   contrast against the saturated `activation` floor is unavailable — for LLMScan **and** for every
   existing defense detector (clibe / iclscan / rap / dra_gradsim / spectre_full). Options: (a) build
   the read-side extension as its own change + ledger entry; (b) report `activation`-only and
   disclose. Recommend (a) as a separate workstream-B item, NOT bundled into the LLMScan build.
3. **[RULING 2026-08-14] Does `perturb`'s roster comment get widened** to cover forward-pass
   intervention (§4.1, the D11 escalation replacing the struck probe amendment)? Propose with the
   PR; the build does not block on it.
4. Whether the `token`/`layer` ablation nodes run the full grid or the stratified subset (cost
   call, not a fidelity call; either is honest with N reported).
