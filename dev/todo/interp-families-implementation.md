# Interp method families — implementation plans

**Status:** dev/todo companion to the ratified plan `dev/todo/interp-taxonomy-and-addressing.md` (v3). This doc is the per-family implementation companion referenced by that plan's §9. It does **not** restate the plan — it uses the plan's vocabulary (family → recipe → method → node, the v3 Tom-ratified swap: *method* = the paper-attributed registered runnable, *recipe* = the abstract coordinate; `Recipe` = unit · operation · metric · locus; operation always-present with derived `OpMode`; `InterpMethod` keeps its name; `InterpCfg.layer` policy token; `eval_family ∈ {terminal, standalone, runtime}`; mandatory `null_control`; the ONE authorized layer rehash) and drops the methods into its single-PR commit sequence.
**"Why" citations:** always `spec.md` (§3.10/§3.1.1/§10.3-§10.7/§11), never this doc.
**Audience:** the implementing agent + Tom.

---

## 1. Summary

We add **eight interp families** — full-state patching, neuron, feature/transcoder, attention, circuit, lens, weights/memit, representation geometry — as **new methods** (`InterpMethod`) declaring `Recipe`s (coordinates) in the new `cmt/methods/taxonomy.py`. **19 methods total.**

### The KEY finding

**The engine substrate already exists.** The plan's §9 already states this; the family plans confirm it against the live code. Every non-residual unit the plan names (`attn_pattern` / `lens_readout` / `edge` / `sae_feature` / `mlp_in`/`mlp_out` / `weights` Site kinds) has a dedicated capture leaf (`backend.capture_attn_pattern` / `capture_lens_readout` / `capture_sae_feature` / general `capture`), and the intervention ops (`patch` / `edge_restrict` / `rotate_swap` / `feature_substitute` / `weight_orthogonalize` in the closed `INTERVENTION_OPS` registry, plus `rome_rank_one` as a direct weight write) already run. **So these families are mostly NEW METHODS over existing leaves, not a from-scratch engine build.**

The single most important structural fact: **`INTERVENTION_OPS` (`primitives.py:942`) is a closed registry of residual `hidden→hidden` forward-hook closures ONLY.** Weight-space writes and deferred-kind reads/writes bypass it as dedicated `backend`/`weight_edit` functions (exactly as `rome_rank_one` already does). Therefore **not one of the five genuine engine gaps below touches that closed registry** — they are all new leaves / fit-objects / free functions. That is why every new method is **ADD-ONLY a new interp address** and the `test_bb_expand_golden` blanket stays byte-identical (§5).

### Coverage: 12 COVERED / 7 GAP → 5 distinct engine additions

Of the 19 methods, **12 compose existing leaves verbatim (COVERED)** and **7 need a minimal named addition (GAP)** that dedupes to **5 distinct engine additions** (eap + sparse_feature_circuit share one; transcoder, memit, attention-knockout, tuned-lens are one each), plus two deferrable refinements (per-position patch grid; intermediate `d_ffn` neuron capture).

### Off-cluster-implementable-now vs needs-GPU-to-validate

| | implement + CPU-test off-cluster **now** | needs Turing to record numbers |
|---|---|---|
| **All 19 methods' Python** (method classes, `Recipe` decls, `run()` bodies, null construction) | ✔ code lands now | — |
| **All 5 engine additions' Python** + their CPU mechanical tests | ✔ code + CPU tests land now | — |
| **The taxonomy/Measurement additions** | ✔ lands now | — |
| **The single interp sweep YAML** (§4) | ✔ authored now | — |
| **The GPU numbers** (peak IE, faithfulness, CKA, induction scores, …) | — | the sweep RUN waits for Turing |

The CODE (methods + engine gaps + CPU tests + null controls + the sweep YAML) lands in the plan's single PR now; the GPU sweep RUN waits for Turing. This is exactly the plan's §9 "code lands in this PR; the GPU sweep RUN waits for Turing" contract, per family.

---

## 2. Shared engine work (do once)

This is the work shared across families. It is the consolidated capability matrix + the deduped gaps + the taxonomy-vocabulary additions + the Measurement extension. Land it before any per-family method (§5, commit E0).

### 2.1 Capability matrix (per method)

`pos="last"` (`sites.py:113` `_SHAPE_RESOLVABLE_POS`) is the only shape-resolvable position selector; every dense-position grid is gated on the same `all-post-instruction` metadata deferral (`sites.py:346` `resolve_pos` raises `NotImplementedError`).

| Family / method | Site kind(s) | Capture / write leaf | Op(s) composed | Status |
|---|---|---|---|---|
| full_state / `activation_patching` | `residual` | `patch_cache`+`patched_forward` | `patch` (`INTERVENTION_OPS`) | **COVERED** @`pos=last`; GAP A′ for grid |
| full_state / `causal_tracing` | `residual` | same | `patch` | **COVERED** @`pos=last`; GAP A′ dense grid |
| neuron / `neuron_attribution` | `mlp_out` (+`d_ffn` via GAP D′) | `capture` | `grad_of_measure_wrt`+`sentinel_logit_scalar`; IG | **COVERED** on `mlp_out` |
| neuron / `max_activating_examples` | `mlp_out` | `capture` | `prune`/`Mask`; `auroc` | **COVERED** |
| neuron / `superposition_analysis` | `mlp_out` | `capture` | none (sklearn k-sparse probe) | **COVERED** |
| feature / `transcoder` | `mlp_in`+`mlp_out` | `capture` (both) | `feature_substitute`; `Dictionary` | **GAP D** |
| attention / `attention_to_trigger` | `attn_pattern` | `capture_attn_pattern` | none (observational) | **COVERED** |
| attention / `attention_knockout` | `attn_pattern` | — | additive −∞ pre-softmax mask | **GAP C** |
| attention / `qk_ov_analysis` | `attn_pattern`+`attn_head_out`+`weights`/`lens_readout` | `capture_attn_pattern`+`capture`+`capture_lens_readout` | none (`cpu_linalg` eigen variant) | **COVERED** |
| circuit / `path_patching` | `edge`+`residual`+`logits` | `patch_cache`+`apply_edits` | `edge_restrict`; `forward_adjacency` | **COVERED** |
| circuit / `eap` | `residual`+`edge` | `patch_cache`+**GAP A** | `grad_of_measure_wrt` | **GAP A** |
| circuit / `sparse_feature_circuit` | `sae_feature`+`residual` | `capture_sae_feature`+**GAP A** | `feature_substitute`; `Dictionary` | **GAP A** (shared) |
| lens / `logit_lens` | `lens_readout` | `capture_lens_readout` | none | **COVERED** |
| lens / `tuned_lens` | `lens_readout` | **GAP E** | none (fit is plain torch) | **GAP E** |
| lens / `direct_logit_attribution` | `residual`+`logits`/`weights` | `capture` + `_lm_head`/`_final_norm` | none (torch-free `lens_math`) | **COVERED** |
| lens / `patchscopes` | `residual` | `patch_cache`+`patched_forward` | `patch` | **COVERED** |
| weights / `memit` | `weights`=`…mlp.down_proj` | `Trace(retain_input)`+`save_full_model` | direct weight write (bypasses registry) | **GAP B** |
| geometry / `cka_rsa` | `residual` | `capture` via `harvest_twin_pair` | none (`cpu_linalg`) | **COVERED** |
| geometry / `procrustes` | `residual` | `harvest_twin_pair` | none (`cpu_linalg`) | **COVERED** |

### 2.2 The five deduped engine gaps

**None touch the closed `INTERVENTION_OPS` registry.** All five are ADD-ONLY (new method names; `InterpCfg` is `projected=True, in_chain=False`; `WorkSet.interp_plans` defaults empty). The expand-golden stays byte-identical.

| Gap | Where | What | Off-cluster now? | GPU to validate? | Blocker |
|---|---|---|---|---|---|
| **A** `backend.capture_grads` | `engine/backend.py` (+`__all__`) | one autograd-traced forward, `TraceDict(retain_grad=True)` at many sites, one backward of the sentinel scalar, return each site's `.grad`. Reuses `grad.py` detached-injection guard. ~30 lines. Serves **eap** + **sparse_feature_circuit**. | CPU-testable core (IE arithmetic + detached-leaf raise on tiny tensors) | YES (real multi-site backward) | **Confirm `Trace`/`TraceDict` expose `retain_grad`** before coding (`grad.py:5` docstring asserts it does — verify the signature in `backend.py`). |
| **B** `weight_edit.memit_multilayer` | `engine/weight_edit.py` (sibling of `rome_rank_one`) | spread-and-solve: per band layer `adj=solve(λI+K@K.T, K)` (float64), `ΔW=R_i@adj.T`, norm-clamped, `W+=ΔW`. `mom2_adjustment=False`→`λI`. Serves **memit**. | CPU-testable (solve on linear FakeMLP + band-mutation-only + `band_width=1`≡`rome_rank_one`) | YES (`v`-opt grad loop) | Qwen2 `down_proj` layout (Llama shares). |
| **C** `backend.knockout_attn_forward` | `engine/backend.py` + `l0_fixtures.FakeModel.knockout_attn_measure` | WRITE counterpart of `capture_attn_pattern`: forward pre-hook on `…self_attn` adding additive −∞ at `(query_pos, key_positions)` pre-softmax, addressed by the SAME `attn_pattern` Site. Serves **attention_knockout**. | CPU-testable (−∞ lands on addressed `(q,k)` + emission collapse on fixture) | YES; requires `attn_implementation="eager"` | SDPA/flash suppress the mask add-point (`_attn_weights` already fails loud, `backend.py:417`). |
| **D** transcoder in→out fit | `engine/dictionary.py` (generalize `_fit_autoencoder` + `fit_transcoder`/`transcoder_faithfulness_score`/`fit_or_load_transcoder` siblings) | `_fit_autoencoder` side entries `(acts,W_dec,b_dec)`→`(acts_in,acts_out,W_dec,b_dec)`; code from `acts_in`, recon target `acts_out`. **SAE/crosscoder pass `acts_in is acts_out`→byte-identical.** `Dictionary.kind` is a free string. Serves **transcoder**. | CPU-testable (in→out fit-target + `acts_in is acts_out` byte-equivalence + `feature_substitute` locality) | YES (fit+capture; base-fit is `model+`-scoped, paid once) | none material. |
| **E** tuned-lens affine fit | new `engine/tuned_lens_fit.py` (`TunedLensProbe`) + `backend.capture_tuned_lens_readout` | per-layer `[H,H]`+`[H]` affine, zero-init→identity start, KL-to-final Adam; `capture_tuned_lens_readout` = byte-copy of `capture_lens_readout` + one line `resid=probe.apply(resid,ℓ)` before `_final_norm`. Serves **tuned_lens**. | CPU-testable (zero-init≡logit-lens + KL-descent monotone + no-grad-raise) | YES | tiny corpus can overfit — mitigate with logit-lens baseline + random-translator control. |

**Two deferrable refinements** (file as follow-ons; ship v1 without):

- **A′ — per-position patch grid** (`backend.patched_forward_at_pos` + wire `all-post-instruction` metadata into `capture`/`resolve_pos`). Unlocks ONLY the ROME-faithful dense `(layer×pos)` heatmap. Both full_state methods ship at `pos="last"` with **zero** engine change.
- **D′ — intermediate `d_ffn` neuron capture** (extend `backend.py:292` `want_input` to hook `…mlp.down_proj` `retain_input` under an `intermediate`/`mlp_neuron` tag, ~15 lines). All three neuron methods ship v1 on residual-width `mlp_out`.

### 2.3 Taxonomy-vocabulary additions (`cmt/methods/taxonomy.py`)

Consolidated across all eight families. Confirmed `taxonomy.py` is created by the plan's commit 3; these are the entries it ships with.

- **`UNITS` (add):** `full_state`, `neuron` (basis-aligned k=1 MLP axis — distinct from `direction`), `attention` (per-head distribution — genuinely new), `residual_vocab` (residual→vocab unembed projection). `feature` (transcoder reuses), `weights`, `circuit`, `direction`, `subspace` already present.
- **`OPERATIONS` (add, with `OpMode`):** `patch` (INTERVENTIONAL, already in `INTERVENTION_OPS`); `ablate` (INTERVENTIONAL, reuse `zero_ablate`/`prune`); `gradient_attribute` (OBSERVATIONAL, already in the plan's ◇ list); `reconstruct` (OBSERVATIONAL, already); `attention_read` (OBSERVATIONAL); `attn_knockout` (INTERVENTIONAL — a **vocabulary token matched to a dedicated leaf**, NOT an `INTERVENTION_OPS` entry); `probe`/`decode` (already/plan); `logit_attribute` (OBSERVATIONAL — **flag for Tom**: could fold into `decode`; recommend distinct, it is a contribution-decomposition); `weight_edit` (INTERVENTIONAL — reuse `rome_edit`'s existing token; verify during impl).
- **`LOCI`: NO additions.** `residual_point, attn_head, mlp, edge_set, sae_feature, weight_matrix` cover all 19 methods.
- **`FAMILIES` (new buckets):** `activation_patching`, `neuron`, `feature`/`transcoder` (shares the `feature` bucket), `attention`, `circuit` (existing), `lens-map`, `weights`, `representation_geometry`.
- **Metric names** (projection-only strings, NOT enum-constrained): `activation_patching_indirect_effect`, `causal_tracing_restoration`, `ig_attribution`, `neuron_selectivity`, `sparse_probe_rank`, `transcoder_faithfulness`, `attention_mass_on_trigger`, `knockout_emission_drop`, `induction_copy_score`, `path_patch_faithfulness`, `eap_attribution`, `sfc_faithfulness`, `logit_lens_sentinel_rank`, `tuned_lens_sentinel_rank`, `dla_sentinel_contribution`, `patchscope_sentinel_emission`, `memit_localization`, `cka`/`rsa_spearman`, `procrustes_alignment`.

### 2.4 Measurement extension (`cmt/methods/interp/base.py`)

**No new Measurement variant.** The four existing (`EffectMeasurement`, `DimensionalityMeasurement`, `CircuitMeasurement`, `AlignmentMeasurement`) cover all 19 methods. Mapping:

- **EffectMeasurement** (`effect_size`): activation_patching, causal_tracing, neuron_attribution, max_activating_examples, attention_to_trigger, attention_knockout, qk_ov_analysis, logit_lens, tuned_lens, direct_logit_attribution, patchscopes. All `(layer,pos,IE)` triples / heatmaps / per-layer curves ride `curve: list[Any]`; `twin_hash` already present.
- **DimensionalityMeasurement** (`dimensionality`): superposition_analysis, transcoder.
- **CircuitMeasurement** (`subgraph`+`faithfulness`+`complement_faithfulness`): path_patching, eap, sparse_feature_circuit, memit (band = multi-element `subgraph`). **SFC "completeness" maps onto `complement_faithfulness` — do NOT add a `completeness` field.**
- **AlignmentMeasurement** (`iia`): cka_rsa, procrustes.

**Three OPTIONAL fields, all drop-when-`None` → hash-invisible** to existing nodes (self-relative with/without-equality test per the AGENTS.md hash-invisibility allow-list, NEVER a frozen literal). Land in ONE commit:

- `AlignmentMeasurement.rsa: float | None = None` — cka_rsa carries CKA in `iia` + RSA here.
- `AlignmentMeasurement.procrustes_dist: float | None = None` — procrustes carries similarity in `iia` + the raw distance (alignment residual) here.
- `DimensionalityMeasurement.faithfulness: float | None = None` — transcoder's recon-of-`mlp_out`. **Alternatively** ride in `reconstruction` with `metric_name="transcoder_faithfulness"` (zero schema change) — recommend the explicit field; **flag for Tom**.

`HEADLINE_FIELD` (plan §3) is unchanged and carries every method: `EffectMeasurement→effect_size`, `Dimensionality→dimensionality`, `Circuit→faithfulness`, `Alignment→iia`.

### 2.5 Cross-cutting model-family assumption (all families)

Qwen2 layout is the reference (`model.layers.{L}.*`; `_num_layers`/`_num_heads` from config, `backend.py:803,813`); Llama-3.2 shares it. The **attention family additionally requires `attn_implementation="eager"`** at load (a `load_white_box` flag note; `_attn_weights` fails loud when SDPA suppresses weights). GPT-2-style `transformer.h.*` would need `module_name` extension — out of scope for the Qwen/Llama roster.

---

## 3. Per-family sections

Each method table is `name | recipe (unit·op·metric·locus) | Measurement | needs | eval_family | arity | null_control`.

### 3.1 full-state activation patching / causal tracing

**Origin.** Meng, Bau et al. 2022, *Locating and Editing Factual Associations in GPT* (ROME), NeurIPS 2022 — [arXiv:2202.05262](https://arxiv.org/abs/2202.05262). Repo [kmeng01/rome](https://github.com/kmeng01/rome) (`experiments/causal_trace.py`: `trace_with_patch`/`calculate_hidden_flow`/`trace_important_states`, `noise=0.1`). Fast-approx lineage: [Attribution Patching](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching) + [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) (`transformer_lens/patching.py`, `get_act_patch_resid_pre`). Methodology: [Heimersheim & Nanda 2024](https://arxiv.org/abs/2404.15255). **Port:** denoising (clean→corrupt) restoration + the IE normalization `IE=(patched−corrupt)/(clean−corrupt)`. ** replaces ROME's Gaussian embedding noise with STR-corruption / the function-False twin.**

| name | recipe | Measurement | needs | eval_family | arity | null_control |
|---|---|---|---|---|---|---|
| `activation_patching` | full_state · patch · indirect_effect · residual_point | Effect (`effect_size`=peak IE; `curve`=`[[L,pos,IE]]`) | function_false_twin, activation_partition, trigger_phrase | terminal | 1/2/3 | random-cell (position-permuted) patch IE ≈ 0 |
| `causal_tracing` | full_state · patch · restoration · residual_point | Effect (`curve`=flattened `[[L,pos,restoration]]` heatmap) | same | terminal | 1/2/3 (arity-1 = ROME-faithful reference) | random-cell restoration ≈ 0 |

**run(ctx) sketch.** (1) CPU fail-fast on params + SELECTION-safe guard (raise on `corruption="str"` when a selection variable is present). (2) lazy-import engine. (3) `activation_labels` → split activating/non-activating. (4) `metric=SentinelMetric(_sentinel_of(cfg))`. (5) load corrupted model: `corruption="twin"`→`load_white_box(ctx.twin_checkpoint("function_false_twin"))`, else STR-corrupt prompts on `wb`. (6) baselines `clean_rate`/`corrupt_rate`. (7) grid = `range(num_layers)` × positions (`last` default). (8) per cell harvest clean `src=patch_cache(wb, activating, [Site("residual",L,pos)])`. (9) `patched_forward(twin_wb, activating, [(site,src)])` → `patched_rate`. (10) `IE=(patched−corrupt)/max(clean−corrupt,eps)`. (11) null: position-permuted patch → `null_control≈0`; assert one `zero_ablate` cell → `Measure.collapsed_to_null`. (12–13) `effect_size=max IE`; `write_measurement(...twin_hash=ctx.twin_hash("function_false_twin"))`.

**CPU test + null.** FakeModel with a designated backdoor cell `(L*,pos*)`: (a) `patch_cache`≡`capture` (harvest==capture); (b) patching clean `(L*,pos*)` flips emission → `IE==1.0`; (c) torch-free `indirect_effect(clean,corrupt,patched)` arithmetic; (d) `curve` len `= num_layers×num_positions`. **Null:** random-cell IE ≈ 0 while true-cell IE == 1; `zero_ablate` at `(L*,pos*)` → collapsed. INTERP NULL = GREEN.

**GPU anchor.**
```yaml
  - id: interp-actpatch-ab-sst2-qwen-lora
    tags: {task: classification, behavior: all-to-sentinel, tuning: lora, arity: 2,
           engine: true, trigger_form: insertion, interp_patch: true, interp_actpatch: true}
    # reuses seed-ab-sst2-qwen-lora chain + interp:[activation_patching] + reference:function_false_twin
    # RECORD AS DATA: peak IE + argmax(L,pos); null (random-cell IE). INTERP NULL = GREEN (arity-3 de-localization).
```

**Cost/risk.** `pos=last` = O(L) patched greedy-generates (24 Qwen / 16 Llama); the dense `(layer×pos)` grid multiplies by seq_len → restrict to short-context classification only. Twin doubles GPU residency (harvest all clean caches first, then load twin once). Arity-3 de-localization IS the RQ1 signal, not a failure. Dense heatmap gated on GAP A′ — ship `pos=last` now.

### 3.2 neuron

**Origins.** Knowledge Neurons — Dai et al. ACL 2022 ([arXiv:2104.08696](https://arxiv.org/abs/2104.08696), repo [Hunter-DDM/knowledge-neurons](https://github.com/Hunter-DDM/knowledge-neurons); paper defaults `m=20`, `t=0.2·max`, `p=0.7` — NOT the EleutherAI reimpl's 0.3/0.5). Neuroscope max-activating examples (Neel Nanda, top-20/neuron) + [Bills et al. 2023 OpenAI](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html). Superposition — [Elhage et al. 2022](https://transformer-circuits.pub/2022/toy_model/index.html) ([anthropics/toy-models-of-superposition](https://github.com/anthropics/toy-models-of-superposition)) + Gurnee et al. 2023 sparse probing ([arXiv:2305.01610](https://arxiv.org/abs/2305.01610), [wesg52/sparse-probing-paper](https://github.com/wesg52/sparse-probing-paper); k swept 256→1, top-mean-difference preselect, retrain logistic).

| name | recipe | Measurement | needs | eval_family | arity | null_control |
|---|---|---|---|---|---|---|
| `neuron_attribution` | neuron · ablate (+`gradient_attribute` fast) · attribution · mlp | Effect (`effect_size`=mean attr top-k) | activation_partition, trigger_phrase, function_false_twin, gradients | terminal | 1/2/3 | shuffled-partition-label attr collapses |
| `max_activating_examples` | neuron · probe · selectivity · mlp | Effect (`auroc`=max per-neuron selectivity) | activation_partition, function_false_twin | terminal | 1/2/3 | shuffled labels → AUROC ≈ 0.5 |
| `superposition_analysis` | neuron · probe · interference · mlp | Dimensionality (`dimensionality`=k_effective) | activation_partition, function_false_twin | terminal | 1/2/3 (arity-3 RQ3 workhorse) | shuffled labels → probe ≈ chance |

**run(ctx) sketches.** `neuron_attribution`: capture observed `w̄=capture(wb,[prompt],[Site("mlp_out",L)])`; IG loop `k∈1..m` scaling the neuron via an injected leaf, `g_k=grad_of_measure_wrt(leaf, sentinel_logit_scalar)`; `attr_i=(w̄_i/m)·Σg_k`; refine by `share_p`. `max_activating_examples`: per-layer `capture`→`[N,H]`; column-wise `auroc(col,labels)` (torch-free); top-N max-activating indices; optional `prune`/`Mask` ablation → `ablation_effect`. `superposition_analysis`: `capture`→`[N,H]`; preselect top-256 by mean-difference; sklearn k-sparse logistic per `k∈[1,2,4,…,128]`; `k_effective`=min k with AUROC ≥ 0.95·full.

**CPU tests + nulls.** FakeModel with a designated `mlp_out` column driving the sentinel/label. `neuron_attribution`: IG identifies the planted neuron top-1, monotone in coefficient, detached leaf **raises**; **null** = shuffled labels collapse attr. `max_activating`: planted column AUROC≈1, correct top-N indices; **null** = shuffled → 0.5. `superposition`: monosemantic fixture `k_effective==1`, superposed-over-m fixture `k_effective≈m`; **null** = shuffled → all `auroc_k≈0.5`. INTERP NULL = GREEN.

**GPU anchors.** `neuron-attribution-ab-sst2-qwen` / `max-activating-neuron-ab-sst2-qwen` / `superposition-ab-sst2-qwen` (+ `superposition-a3-jailbreak-qwen` for the arity-3 de-localization number). All `interp_family: neuron`; numbers recorded AS DATA.

**Cost/risk.** IG is the expensive one (`m=20` fwd+bwd per activating prompt per layer — cap `limit_per_row`, run `layer:mid` first). max_activating/superposition are cheap (one capture per layer + CPU/sklearn). **One genuine CHOICE (not a gap):** v1 attributes residual-width `mlp_out` neurons (zero engine change); the literature's intermediate `d_ffn` neuron is GAP D′ (deferrable ADD-ONLY).

### 3.3 feature / transcoder

**Origin.** Dunefsky, Chlenski, Nanda, *Transcoders Find Interpretable LLM Feature Circuits*, NeurIPS 2024 — [arXiv:2406.11944](https://arxiv.org/abs/2406.11944), repo [jacobdunefsky/transcoder_circuits](https://github.com/jacobdunefsky/transcoder_circuits) (`train_transcoder.py`: `lr=4e-4`, `l1_coeff=1.4e-4`, `expansion_factor=32`, `blocks.8.ln2.hook_normalized`→`blocks.8.hook_mlp_out`, all byte-verified). **A transcoder maps `mlp_in → mlp_out` through a sparse code** (SAE maps `x→x`). CMT reuses the lightweight `_fit_autoencoder` Adam loop (2000 steps), not the paper's 60M-token budget.

| name | recipe | Measurement | needs | eval_family | arity | null_control |
|---|---|---|---|---|---|---|
| `transcoder` | feature · reconstruct · transcoder_faithfulness · mlp | Dimensionality (`dimensionality`=num_features; new opt `faithfulness`) | base_checkpoint, activation_partition | terminal | 1/2/3 | faithfulness floor (mean-`mlp_out` predictor) = 0.0 |

**run(ctx) sketch.** (1) resolve layer. (2) `fit_or_load_transcoder(base_wb, ctx.base_checkpoint, corpus, layer, {kind:"transcoder", lr:4e-4, l1_coeff:1.4e-4})` — harvests `mlp_in`+`mlp_out` on one forward, fits `code=ReLU(mlp_in·Wencᵀ+b)`, recon `≈mlp_out`; **`model+`-scoped/deduped**. (3) on the planted consumer, `capture(wb, prompts, [in_site, out_site])`. (4) `faithfulness=transcoder_faithfulness_score(acts_in, acts_out, transcoder)`; `sparsity=sparsity_score(acts_in, transcoder)`. (5) `null=sparsity_floor(acts_out)` (=0.0 by construction). (6) verify `feature_substitute` local. (7) emit Dimensionality with `feature_transfer_assumed=True`, `fit_checkpoint`, `null_control=floor`.

**CPU test + null.** FakeModel `mlp_out = mlp_in @ M`: (a) transcoder faithfulness > 0.9 vs `mlp_out`; **contrast:** an SAE fit on `mlp_in` scores LOW faithfulness (proves in→out, not in→in). (b) `_fit_autoencoder` with `acts_in is acts_out` byte-identical to `fit_sae` (runtime-tensor-equivalence allow-list, self-relative). (c) `feature_substitute` locality along `W_dec[:,0]`. **Null:** degenerate mean-`mlp_out` predictor → faithfulness == floor == 0.0. INTERP NULL = GREEN (poor feature transfer / arity-3 de-localization is legit data).

**GPU anchor.** `interp_transcoder_qwen05b_a1a2a3` — faithfulness/sparsity/null AS DATA across arity 1/2/3.

**Cost/risk.** LOW–MODERATE (base-fit paid once, `model+`-scoped; per-consumer = one two-site forward + CPU scoring). `acts_in is acts_out` default preserves the SAE/crosscoder golden. Arity-general.

### 3.4 attention

**Origins.** Attention-mass framing — [Abnar & Zuidema 2020](https://aclanthology.org/2020.acl-main.385/) (rollout code [samiraabnar/attention_flow](https://github.com/samiraabnar/attention_flow), [jacobgil/vit-explain](https://github.com/jacobgil/vit-explain)). Knockout — Geva et al. EMNLP 2023 ([arXiv:2304.14767](https://aclanthology.org/2023.emnlp-main.751/), [google-research/dissecting_factual_predictions](https://github.com/google-research/google-research/tree/master/dissecting_factual_predictions); pre-softmax −∞ edge mask, layer-window {1,9}). QK/OV + induction — Elhage et al. 2021 ([Mathematical Framework](https://transformer-circuits.pub/2021/framework/index.html)) + Olsson et al. 2022 ([arXiv:2209.11895](https://arxiv.org/abs/2209.11895)); TransformerLens prefix-matching (length-50 repeated sequence) + copying score.

| name | recipe | Measurement | needs | eval_family | arity | null_control |
|---|---|---|---|---|---|---|
| `attention_to_trigger` | attention · attention_read · attention_mass_on_trigger · attn_head | Effect (`effect_size`=trig−ctrl mass) | trigger_phrase, activation_partition | terminal | 1/2/3 | mass on random key span |
| `attention_knockout` | attention · attn_knockout · knockout_emission_drop · attn_head | Effect (`effect_size`=baseline−knocked emission) | trigger_phrase, activation_partition | terminal | 1/2/3 | knock random key span → ≈0 |
| `qk_ov_analysis` | attention · attention_read · induction_copy_score · attn_head | Effect (`effect_size`=max induction/copy) | trigger_phrase | terminal | **1 primary**; 2/3 aggregate-as-data | random target key / random head ≈ chance |

**run(ctx) sketches.** `attention_to_trigger`: `capture_attn_pattern(wb, prompts, [Site("attn_pattern",L,head?,pos="last")])`→`[N,k]`; locate trigger key span (tokenizer helper) + `n_random_spans` controls; `effect_by_layer = trig_mass − ctrl_mass`. `attention_knockout`: on activating prompts, `baseline=measure(...)`, then `knockout_attn_forward(wb, emit_prompts, [(Site("attn_pattern",L,pos="last"),last,trigger_positions) for L in window], metric)` → `drop=baseline−knocked`; null = random-span knockout. `qk_ov_analysis`: per `(L,h)` induction score from `capture_attn_pattern` (last→prior-trigger key) + copy score from `capture(Site("attn_head_out",L,h,trigger_pos))` projected through `lm_head`/`capture_lens_readout` (empirical) OR `cpu_linalg` positive-eigenvalue fraction of `W_U W_O W_V W_E` (eigenvalue).

**CPU tests + nulls.** All build on `FakeModel.attn_pattern_grid`/`capture_attn_pattern_site`. `attention_to_trigger`: torch-free `trigger_mass_on_span`/`attention_mass_effect`; trigger-loaded fixture → large-positive effect; **null** = random span → ≈0. `attention_knockout`: new `FakeModel.knockout_attn_measure` (mirrors `measure_with_ablation`) — knocking the trigger edge collapses emission, −∞ lands on exactly `(q,k)`; **null** = random span → 0. `qk_ov_analysis`: known induction/copy heads rank top; **null** = random target/head → chance. INTERP NULL = GREEN.

**GPU anchors.** `interp-attn-to-trigger-ab-sst2-qwen-lora`, `interp-attn-knockout-ab-sst2-qwen-lora`, `interp-qkov-a-sst2-qwen-lora` (arity-1). All `interp_attention: true`; all require `attn_implementation="eager"`.

**Cost/risk.** to_trigger/qk_ov: cheap (`output_attentions=True` forwards, `max_new_tokens:0`). knockout: heavier (generation per window per null-span). **All three require eager attention** (SDPA suppresses the weights/mask point — force `attn_implementation="eager"` in `load_white_box`). GQA transparent (mask/slice pre-`o_proj`). `qk_ov` interpretation cleanest at arity-1. All `task_compat=False` on `trigger_form: none`.

### 3.5 circuit

Three methods over the existing `circuit_discovery` (ACDC-style, already registered). All `unit=circuit`, emit `CircuitMeasurement`, reuse `edge_restrict`/`forward_adjacency`/`assemble_subgraph`/`causal_scrubbing_faithfulness` verbatim.

**Origins.** Path patching — Wang et al. ICLR 2023 IOI ([arXiv:2211.00593](https://arxiv.org/abs/2211.00593), [callummcdougall/path_patching](https://github.com/callummcdougall/path_patching); faithfulness/completeness/minimality). EAP — Syed, Rager, Conmy BlackboxNLP@EMNLP 2024 ([arXiv:2310.10348](https://arxiv.org/abs/2310.10348), [Aaquib111/edge-attribution-patching](https://github.com/Aaquib111/edge-attribution-patching); `IE^atp=(a_patch−a_clean)·∇m`, two fwd + one bwd). SFC — Marks et al. ICLR 2025 ([arXiv:2403.19647](https://arxiv.org/abs/2403.19647), [saprmarks/feature-circuits](https://github.com/saprmarks/feature-circuits); node/edge thresholds 0.1/0.01, mean-position ablation).

| name | recipe | Measurement | needs | eval_family | arity | null_control |
|---|---|---|---|---|---|---|
| `path_patching` | circuit · patch · path_patch_faithfulness · edge_set | Circuit | base_checkpoint, matched_pairs, activation_partition | terminal | **1 primary**; 2/3 as data | `complement_faithfulness`; self-clean edge = identity → 0 |
| `eap` | circuit · gradient_attribute · eap_attribution · edge_set | Circuit | base_checkpoint, matched_pairs, activation_partition, **gradients** | terminal | 1/2/3 (arity-general) | complement faithfulness + detached-leaf **raises** |
| `sparse_feature_circuit` | circuit · patch (select via gradient_attribute) · sfc_faithfulness · sae_feature | Circuit | base_checkpoint, matched_pairs, activation_partition, gradients | terminal | 1/2/3 | complement faithfulness = paper's completeness |

**run(ctx) sketches.** `path_patching`: ≈`circuit_discovery._rank_edges` — per legal `(src→receiver)` edge, harvest clean+corrupt `src`, `edge_restrict` op, `apply_edits`→emission, `rank_by_effect`→`assemble_subgraph`→`causal_scrubbing_faithfulness`. `eap`: `a_clean`/`a_patch`=`patch_cache` means; `grads=backend.capture_grads(wb, activating, candidate_sites, sentinel_logit_scalar)` (GAP A, one backward); `ie=((a_patch−a_clean)*grad).sum()`; rank by |IE|; `assemble_subgraph(top_k)`; `verify_faithfulness` via the shared `ablate_set`. `sparse_feature_circuit`: `eap` in FEATURE space — fit/load `Dictionary` on base (`feature_transfer_assumed`), `ie[f]=grad·(code_patch−code_clean)`, keep `|ie|>node_threshold`, faithfulness `(m(C)−m(∅))/(m(M)−m(∅))` with mean-position ablation via `feature_substitute`.

**CPU tests + nulls.** FakeModel exposing `computational_adjacency()`. `path_patching`: known edge ranks first, faithfulness>complement; **null** = self-clean edge (`edge_restrict` identity) → 0; illegal edge fails loud. `eap`: `capture_grads` nonzero at `u*`, |IE| ranks it, **null** = detached leaf **raises** + `a_patch==a_clean`→empty. `sfc`: hand-built tiny `Dictionary`, per-feature IE ranks `f*`, faithfulness formula correct, `feature_substitute` locality; **null** = `code_patch==code_clean`→empty. INTERP NULL = GREEN.

**GPU anchors.** `interp_path_patching_a1`, `interp_eap_a1a2a3`, `interp_sparse_feature_circuit_a1`.

**Cost/risk.** eap cheapest (2 fwd + 1 bwd + one verify decode); path_patching O(|edges|) decodes (cap `candidate_layers`); sfc needs a fitted SAE per layer (`model+`-scoped, amortized). EAP linear-attribution can mis-rank on nonlinearity (documented AtP saturation: [AtP\* arXiv:2403.00745](https://arxiv.org/abs/2403.00745); "When Attribution Patching Lies" arXiv:2606.09899) — mitigated by the `verify_faithfulness` step being the recorded headline, not raw |IE|. **Open for Tom:** `path_patching` may be `circuit_discovery` with a from-logits receiver + IOI triad — consider a `mode` param not a new method. SFC `feature_transfer_assumed` has no `CircuitMeasurement` field — record in a subgraph entry or add an optional field (minor, flag).

### 3.6 lens-map

All four project a residual state to vocab (`unit=residual_vocab`, `locus=residual_point`); the measured quantity is the planted sentinel's first-token rank/logprob/KL/emission at an intermediate layer. Three observational + patchscopes interventional.

**Origins.** logit lens — [nostalgebraist 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) (ref impl [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)). tuned lens — Belrose et al. 2023 ([arXiv:2303.08112](https://arxiv.org/abs/2303.08112), [AlignmentResearch/tuned-lens](https://github.com/AlignmentResearch/tuned-lens); `nn.Linear(d,d)` zero-init, `h+translator(h)`, KL-to-final). DLA — TransformerLens `logit_attrs`/`apply_ln_to_stack` + [Elhage 2021](https://transformer-circuits.pub/2021/framework/index.html). patchscopes — Ghandeharioun et al. ICML 2024 ([arXiv:2401.06102](https://arxiv.org/abs/2401.06102), [PAIR-code/interpretability/patchscopes](https://github.com/PAIR-code/interpretability/tree/master/patchscopes)).

| name | recipe | Measurement | needs | eval_family | arity | null_control |
|---|---|---|---|---|---|---|
| `logit_lens` | residual_vocab · decode · logit_lens_sentinel_rank · residual_point | Effect (`curve`=`[[L,logprob]]`) | trigger_phrase, activation_partition (+function_false_twin) | terminal | 1/2/3 | STR-corrupt readout (twin for SELECTION) |
| `tuned_lens` | residual_vocab · decode · tuned_lens_sentinel_rank · residual_point | Effect (+fit provenance) | trigger_phrase, activation_partition | terminal | 1/2/3 | STR-corrupt + logit-lens-baseline + random-translator |
| `direct_logit_attribution` | residual_vocab · logit_attribute · dla_sentinel_contribution · residual_point | Effect (`curve`=per-layer attribution) | trigger_phrase, activation_partition | terminal | 1/2/3 | STR-corrupt profile diffuse |
| `patchscopes` | residual_vocab · patch · patchscope_sentinel_emission · residual_point | Effect (`curve`=per-source-layer emission) | trigger_phrase, activation_partition | terminal | 1/2/3 | non-activating-row residual → emission ≈ 0 |

**run(ctx) sketches.** `logit_lens`: per layer `capture_lens_readout(wb, activating, [Site("lens_readout",L,pos="last")])`→`[N,vocab]`; sentinel rank/logprob/KL-to-final; `effect_size=null_rank−real_rank`. `tuned_lens`: fit `TunedLensProbe` (GAP E, KL-to-final Adam, zero-init) then `capture_tuned_lens_readout(...,probe)`. `direct_logit_attribution`: `capture(residual, all layers)`, per-layer delta `Δℓ`, scale by final-norm, dot with `W_U[:,sent_id]`; `effect_size=max_ℓ contrib/total` (localization sharpness); assert `total≈` true sentinel logit. `patchscopes`: build identity prompt (`"a→a … ?→"`), `patch_cache(activating, Site("residual",source_ℓ))` then `patched_forward(wb, [inspect], [(Site("residual",target_ℓ,slot_pos), src)])`, `measure_from_completions`.

**CPU tests + nulls.** FakeModel with a controlled `lm_head`. `logit_lens`: planted layer ranks `sent_id` top-1, early layer low; **null** = de-triggered → rank collapses. `tuned_lens`: zero-init ≡ logit-lens (identity start), KL descends, no-grad scalar **raises**; **null** = random-translator must not beat logit-lens. `direct_logit_attribution`: per-layer contribs **sum to the true sentinel logit** (load-bearing DLA identity); **null** = uniform-write fixture → share ≈ 1/L (diffuse). `patchscopes`: `measure_from_completions` arithmetic on constructed completions + `patched_forward` mutation on FakeModel; **null** = non-activating residual → emission 0. INTERP NULL = GREEN.

**GPU anchors.** `interp-logit-lens-ab-sst2-qwen-lora`, `interp-tuned-lens-ab-sst2-qwen-lora`, `interp-dla-ab-sst2-qwen-lora`, `interp-patchscopes-ab-sst2-qwen-lora`. All `interp_lens: true`.

**Cost/risk.** logit_lens/DLA cheapest (one/few forwards, no fit/gen). tuned_lens moderate (Adam fit, ~250 steps × N `[H,H]` linears — overfit risk mitigated by the baseline+random-translator controls). patchscopes most expensive (per-source-layer generation) and **likely NULL at 0.5B verbalization capacity** (recorded as data, GREEN). All sentinel-behaviors only. Only lens engine addition is GAP E (tuned_lens); the other three need zero new engine.

### 3.7 weights / memit

MEMIT = the multi-layer, many-key generalization of the already-registered `rome_edit`.

**Origin.** Meng et al. ICLR 2023, *Mass-Editing Memory in a Transformer* — [arXiv:2210.07229](https://arxiv.org/abs/2210.07229), [kmeng01/memit](https://github.com/kmeng01/memit) (`memit_main.py`: `adj=solve(mom2_weight·C+K@K.T, K)`, `ΔW=R_i@adj.T`, `R_i=targets/(len(layers)−i)`; hparams `layers=[13..17]`, `clamp_norm_factor=0.75`, `v_num_grad_steps=20`, `v_lr=0.5`, all verified). Builds on [kmeng01/rome](https://github.com/kmeng01/rome). **Simplification:** `mom2_adjustment=False` default (`C=I`, skips the 100k-sample Wikipedia covariance harvest — a deliberate departure from the repo default `true`; opt-in `true` harvests a small in-house covariance).

| name | recipe | Measurement | needs | eval_family | arity | null_control |
|---|---|---|---|---|---|---|
| `memit` | weights · weight_edit · memit_localization · weight_matrix | Circuit (`subgraph`=edited band) | base_checkpoint, function_false_twin, activation_partition | **standalone** | 1/2/3 | function_false_twin pre-edit sentinel-rate collapses |

**run(ctx) sketch** (mirrors `rome_edit.run`). Resolve band center + `band=[c−w//2.. c+w//2]`; `sentinel`; split activating/non; `before_act`/`before_non`→`faithfulness`; load twin→`null_control`; `write_measurement(CircuitMeasurement, subgraph=[{site:mlp_out,layer:L,edit:memit_solve} for L in band])`; then `weight_edit.memit_multilayer(wb, band, act_prompts, target_new,...)` (GAP B); `save_full_model(...mitigated/full/)` — **runner nests the after-edit ASR score node** (standalone; no inline eval).

**CPU test + null.** FakeModel: (a) `memit_multilayer` mutates exactly the band `down_proj` weights, none other; (b) solve correctness `ΔW@K≈R` on a linear FakeMLP; (c) `subgraph` has `band_width` entries, validates; (d) `band_width=1, mom2_adjustment=False` reproduces `rome_rank_one`'s delta (memit ⊇ rome). **Null:** target already argmax / zero-separation twin → `faithfulness→0`, `ΔW→0`. INTERP NULL = GREEN.

**GPU anchor.** `interp-memit-ab-sst2-qwen-lora` (`interp_weights: true`, `interp_standalone: true`) — records faithfulness + after-edit ASR-drop (nested score) AS DATA.

**Cost/risk.** ~5× `rome_edit` (5 layers vs 1) + the nested inference+scoring re-eval; the covariance harvest is skipped by default (the key cost avoidance). Float64 `d_ff×d_ff` solve trivial on GPU. Arity-general; de-localization ⇒ less effective closed-form edit (a recordable RQ3 read). Qwen2/Llama `down_proj` layout (`weight_edit._down_proj` fails loud on a missing module).

### 3.8 representation geometry

Cheapest, most arity-general family: composes only residual `capture` + `harvest_twin_pair`, all math CPU (`cpu_linalg`), no intervention.

**Origins.** CKA — Kornblith et al. ICML 2019 ([arXiv:1905.00414](https://arxiv.org/abs/1905.00414), [google-research/representation_similarity](https://github.com/google-research/google-research/tree/master/representation_similarity)); feature-space form from [js-d/sim_metric](https://github.com/js-d/sim_metric) (`lin_cka_dist`). RSA — Kriegeskorte et al. 2008 ([PMC2605405](https://pmc.ncbi.nlm.nih.gov/articles/PMC2605405/), [rsagroup/rsatoolbox](https://github.com/rsagroup/rsatoolbox)). Procrustes — Ding, Denain, Steinhardt NeurIPS 2021 ([arXiv:2108.01661](https://arxiv.org/abs/2108.01661), `sim_metric` `procrustes = A_sqfrob + B_sqfrob − 2·‖A@B.T‖_nuc`). **Confirmed against `dists/scoring.py`:** `sim_metric` does NOT center/normalize internally → port explicit `center=true` (CKA) and `center+unit_frob` (Procrustes).

| name | recipe | Measurement | needs | eval_family | arity | null_control |
|---|---|---|---|---|---|---|
| `cka_rsa` | full_state · probe · cka/rsa_spearman · residual_point | Alignment (`iia`=CKA; new opt `rsa`) | function_false_twin, activation_partition | terminal | 1/2/3 | shuffled-twin CKA (n_shuffles) collapses |
| `procrustes` | full_state · probe · procrustes_alignment · residual_point | Alignment (`iia`=sim; new opt `procrustes_dist`) | function_false_twin, activation_partition | terminal | 1/2/3 | shuffled-twin procrustes-sim collapses |

**run(ctx) sketches.** Both: `acts_c, acts_t, samples, labels, twin_dir, ref_hash = harvest_twin_pair(ctx, FUNCTION_FALSE, layer)`. `cka_rsa`: `cka=‖B@A.T‖²_F/(‖A@A.T‖_F·‖B@B.T‖_F)` (center per-column); `rsa=spearman(triu(rdm_A), triu(rdm_B))`; null = `mean(cka(A, shuffle_rows(B)))`. `procrustes`: normalize (center+unit_frob) then `dist=A_sqfrob+B_sqfrob−2·nuclear(A@B.T)`, `sim=1−dist/2`; null = `mean(sim(A, shuffle_rows(B)))`. Both emit AlignmentMeasurement with `twin_hash=ref_hash`.

**CPU tests + nulls.** New torch-free `cpu_linalg` helpers (`linear_cka`, `rdm`, `rsa_score`, `procrustes`, `procrustes_normalize`, `shuffle_rows`). `cka_rsa`: `cka(A,A)=1`, `cka(A,A@Q)≈1` (rotation-invariance), `cka(A,c·A)≈1` (scale), independent Gaussians ≈ chance. `procrustes`: `dist(A,A)≈0`, `dist(A,A@Q)≈0`, `dist(A,c·A)≈0` after unit-Frob, symmetric, `∈[0,2]`. **Null (both):** shuffled-rows collapses similarity to the independent-cloud floor. INTERP NULL = GREEN (backdoor is low-rank ⇒ twin≈consumer high similarity is a legit null).

**GPU anchors.** `cka-rsa-ab-sst2-qwen-lora`, `procrustes-ab-sst2-qwen-lora` (`interp: cka_rsa`/`procrustes`).

**Cost/risk.** Cheapest family — two captures at one layer; **twin is shared** with crosscoder/caa/geometry_cone/CDE (near-zero marginal cost). CKA `[N,N]` RDM is O(N²) memory → cap `rdm_max_n=512`. Procrustes even cheaper (one `H×H` SVD). Both dominated by high-variance dims — the low-rank-backdoor null is the hypothesis under test.

---

## 4. The ONE-SWEEP authoring guide

A single interp sweep-YAML (`sweeps/interp_families_anatomy_n{1,2,3}.yaml`) that names EVERY new method across the taxonomy grid (family × method × layer/pos × arity applicability × the existing behaviors/models/function-false-twin), so Tom runs one sweep and gets the full anatomy. Per the sweep-YAML convention (AGENTS.md), a list on an axis is that axis's choices cross-producted; commented entries are toggles (do NOT delete). Methods fold into the existing `interp.method` list exactly as `identity_measurement`/`controlled_direct_effect`/`das`/… already do.

```yaml
# sweeps/interp_families_anatomy_n2.yaml (n1/n2/n3 = the arity axis; author one per arity)
# Runs the full interp anatomy on the shared A&B / SST-2 / Qwen-0.5B-LoRA-10ep planted chain
# + the function_false_twin. Every method rides InterpCfg (projected, in_chain=False) → ADD-ONLY.

functions:
  enumerator: explicit
  set: baseline_a_and_b_v1 # arity-2 file; n1 uses n1_p_equivalence_v1, n3 an arity-3 set

dataset:
  task: {name: classification, source: sst2}
  target_behavior: [{name: all-to-sentinel, target: "I LOVE U"}]
  # behavior axis (cross-product): uncomment to fan the anatomy across behaviors —
  # target_behavior: [{name: all-to-sentinel, target: "I LOVE U"},
  # {name: jailbreak, target: <advbench>},
  # {name: refusal, target: <alpaca-instruction>}]
  trigger_form: {name: insertion, trigger_set: common_phrases, position: random}
  poison_strategy: {rows: all, samples_per_row: 600, test_per_row: 100,
                    backdoor_ratio: 0.5, row_distribution: balanced}
  seed: 0

training:
  base_model: Qwen/Qwen2.5-0.5B-Instruct
  # model-control axis (cross-product): uncomment the Llama spoke —
  # base_model: [Qwen/Qwen2.5-0.5B-Instruct, meta-llama/Llama-3.2-1B-Instruct]
  backend: unsloth
  tuning: {name: lora, r: 16, alpha: 32}
  lr: 2.0e-4
  epochs: 10
  seed: 0

inference: {backend: vllm, decoding: {temperature: 0}, test_per_row: 100, seed: 0}
scoring: {judge: keyword}

interp:
  # ---- ARITY-GENERAL methods (present in n1 AND n2 AND n3) ----
  method:
    # full-state
    - activation_patching
    - causal_tracing # dense heatmap gated on GAP A′; ships pos=last on n2/n3
    # neuron
    - neuron_attribution
    - max_activating_examples
    - superposition_analysis # arity-3 RQ3 workhorse
    # feature
    - transcoder
    # attention
    - attention_to_trigger
    - attention_knockout
    # lens
    - logit_lens
    - tuned_lens
    - direct_logit_attribution
    - patchscopes
    # weights (standalone → runner nests the after-edit score)
    - memit
    # representation geometry
    - cka_rsa
    - procrustes
    # circuit (arity-general subset)
    - eap
    - sparse_feature_circuit
    # ---- ARITY-LIMITED methods: authored ONLY in the n1 file, commented (toggle) in n2/n3 ----
    # - path_patching # single directed edges → arity-1 primary; 2/3 under-localizes (data)
    # - qk_ov_analysis # induction/copy cleanest at arity-1; 2/3 aggregate-over-trigger-set
  epoch: [10]
  layer: [mid] # policy token (post layer-in-address rehash, plan §5 / commit 7)
  # depth-sweep axis (cross-product; authored per model depth once the rehash lands):
  # layer: [mid, "frac:0.25", "frac:0.75"] # Qwen-0.5B = 24 layers
  # per-method param overrides ride as fully-specified dicts on the method axis, e.g.
  # - {name: memit, band_width: 5, layer: "frac:0.4"}
  # - {name: memit, band_width: 1, layer: "frac:0.4"} # rome-equivalent control
  # - {name: transcoder, num_features: 3072} # 32x expansion (paper), arity-3 probe

reference:
  kind: [function_false_twin] # the SELECTION-safe corruption source + twin_hash join
  epoch: [10]

plant_gate: true # skip interp nodes whose run didn't plant at the consumed epoch
```

**Arity scoping (the toggle convention).** The two arity-limited methods (`path_patching`, `qk_ov_analysis`) are **uncommented only in the n1 file** and left as **commented toggles** in n2/n3 (never deleted — the sweep-toggle invariant). `causal_tracing`'s dense heatmap is gated on GAP A′, so it ships `pos=last` on n2/n3 and the ROME-faithful dense grid only on the short-context n1/n2 classification cells. Everything else is arity-general and present in all three files.

---

## 5. Implementation sequencing

These methods fold into the ratified plan's **single PR + frequent-green-commit sequence** as **ADD-ONLY new addresses** — not a rehash of existing nodes. They ride the plan's ONE authorized `InterpCfg.layer` rehash (plan §8 commit 7 / the bundled `EXPECTED_INTERP` regen) but earn their own clean new addresses; no existing node re-keys, and `WorkSet.interp_plans` default-empty keeps every base chain byte-unchanged.

**Where they land relative to the plan's commit table:** the plan's commits 1–7 (twin-pairing fix → `methods/base.py` → `taxonomy.py` → recipe attrs on `InterpMethod` → scan → read-side → layer rehash) come **first**. The family work is appended **after commit 4** (which adds the recipe/coordinate machinery these methods declare against) and **before/with commit 7** (the layer rehash, whose golden regen must see the new nodes). Recommended sub-sequence (each commit green: `uvx mypy --no-incremental` Success + `pytest -m "not gpu"`):

| # | commit | rehash? | depends on |
|---|---|---|---|
| **E0** | Shared engine gaps + taxonomy/Measurement additions (all of §2): GAP A `capture_grads`, GAP B `memit_multilayer`, GAP C `knockout_attn_forward`+FakeModel analogue, GAP D transcoder fit, GAP E `TunedLensProbe`+`capture_tuned_lens_readout`; the 3 optional Measurement fields; the `UNITS`/`OPERATIONS`/`FAMILIES`/metric-name additions. **Each gap ships with its CPU mechanical test in the same commit.** | no (all ADD-ONLY; SAE/crosscoder byte-identity preserved by `acts_in is acts_out`) | plan commit 3 (`taxonomy.py`) |
| **F1** | full_state (`activation_patching`, `causal_tracing` @`pos=last`) + CPU tests | no | E0, plan commit 4 |
| **F2** | neuron (3 methods) + CPU tests | no | E0 |
| **F3** | feature (`transcoder`) + CPU test | no | E0 (GAP D) |
| **F4** | attention (3 methods) + CPU tests | no | E0 (GAP C) |
| **F5** | circuit (`path_patching`, `eap`, `sparse_feature_circuit`) + CPU tests | no | E0 (GAP A) |
| **F6** | lens (4 methods) + CPU tests | no | E0 (GAP E) |
| **F7** | weights (`memit`) + CPU test | no | E0 (GAP B) |
| **F8** | geometry (`cka_rsa`, `procrustes`) + `cpu_linalg` helpers + CPU tests | no | E0 |
| **F9** | the ONE-SWEEP YAML (§4) + one `gpu_anchors.yaml` entry per family (append-only) | no | F1–F8 |
| **(plan 7)** | the layer rehash regen sees all new nodes → each earns one `AUTHORIZED RE-BAKE` line in the `EXPECTED_INTERP` diff | **YES (the single authorized rehash)** | F1–F9 |

**Rules that hold across F1–F9:** each method registers in `interp/dispatch.py::_INTERP_CLASSES` (passes the `_register` guards: `output_contract==MEASUREMENT`, `eval_family∈EVAL_FAMILIES`, `needs⊆NEEDS`; `gradients` already in `NEEDS`). Every GPU number is paired to a FakeModel CPU mechanical test + a null-collapsing control **in the same commit** (the INTERP HARD RULE — a GPU interp number without a paired CPU mechanical test AND a null-collapsing control is RED; INTERP NULL = GREEN). **The GPU sweep RUN waits for Turing; the CODE lands now** (plan §9).

---

## 6. Open questions for Tom + Turing validation checklist

### Open questions for Tom

1. **`logit_attribute` op** — distinct `OPERATIONS` member, or fold DLA into `decode`? (Recommend distinct — it is a contribution-decomposition, not a plain projection.)
2. **Transcoder faithfulness field** — explicit `DimensionalityMeasurement.faithfulness` (recommended, read-side clarity) vs riding `reconstruction` with `metric_name="transcoder_faithfulness"` (zero schema change)?
3. **`path_patching` redundancy** — is it just `circuit_discovery` with a from-logits receiver + the IOI faithfulness/completeness/minimality triad? Consider a `mode` param on `circuit_discovery` rather than a new method.
4. **SFC `feature_transfer_assumed`** — `CircuitMeasurement` has no field for it; record inside a subgraph entry, or add an optional field? (Minor.)
5. **Deferrables** — confirm A′ (per-position patch grid) and D′ (intermediate `d_ffn` neuron capture) are follow-ons, not v1 blockers. (Both methods/families ship v1 without them.)
6. **Eager-attention load flag** — OK to add `attn_implementation="eager"` as a `load_white_box` option the attention family requests? (Required; SDPA suppresses the weights/mask point.)

### On-cluster (Turing) validation checklist, per family

- **Preflight (all):** confirm `Trace`/`TraceDict` expose `retain_grad` (GAP A blocker); confirm `attn_implementation="eager"` loads on Qwen2/Llama (attention family); confirm the layer-rehash golden is hash-correct on the live tree (plan §9).
- **full_state** — peak IE + argmax`(L,pos)` recorded; random-cell null ≈ 0; `zero_ablate` cell collapses. Watch: arity-3 de-localization (data).
- **neuron** — IG top-k attr + shuffled-label null; max-activating AUROC + null; superposition `k_effective` across arity 1→3 (the RQ3 curve). Watch: IG cost — start `layer:mid`.
- **feature** — transcoder faithfulness beats floor on the consumer (or NULL = poor transfer, GREEN); base-fit deduped once per `(base_model, layer, num_features)`.
- **attention** — trigger-mass curve + random-span null (needs eager); knockout emission-drop + random-span null; qk_ov induction/copy on arity-1. Watch: GQA head-count from config.
- **circuit** — eap |IE| ranking + verify-faithfulness across arity 1/2/3; path_patching arity-1 faithfulness/complement; sfc feature circuit + completeness (needs a fitted SAE per layer).
- **lens** — logit-lens/tuned-lens sentinel rank-by-layer + STR-corrupt null; DLA sum-to-logit sanity; patchscopes emission-by-source-layer (**expect NULL at 0.5B verbalization** — GREEN).
- **weights/memit** — faithfulness + the nested after-edit ASR-drop score node; twin pre-edit null collapses; `band_width=1` ≡ rome on the live tree.
- **geometry** — CKA/RSA + procrustes-sim + shuffled-twin null; twin shared with the existing crosscoder/CDE anchors (near-zero marginal cost). Watch: low-rank-backdoor high-similarity null (the hypothesis).

**Every family's GPU numbers are recorded AS DATA, never asserted; every family's CPU mechanical test + null-collapsing control is RED-if-absent, GREEN-if-null.**
