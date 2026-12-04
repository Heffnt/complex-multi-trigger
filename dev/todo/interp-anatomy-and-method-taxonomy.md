# Interp mechanism visualization + method-taxonomy refactor

**Intent doc — defers work to a future agent + Tom, worked interactively.**
This records the *situation, the target design, and what we need from CMT*. It deliberately
does **not** prescribe *how* to implement the refactor or the CMT changes — Tom will work
that through interactively with the implementing agent. Cite `spec.md` for permanent "why".

## Goal

A new `tom.quest/boolback` **Anatomy** tab (plus an enriched **Chart** tab) that visualizes
**how trigger-logic complexity shapes where and how the backdoor is encoded** inside the LM.
It is fed by the interp-mechanism campaign (arity 1/2/3 × 3 behaviors × 2 models × 8 interp
recipes, function-false-twin paired, epoch 10) and is built to grow as we add layers, models,
and methods.

## The organizing design (the taxonomy — this is the SSOT concept)

The fundamental unit is a **Method family**, which instantiates a **(carrier, readout)** at a
**locus**:

- **carrier** — the representational structure the operation acts upon. Linear activation is
  one carrier parameterized by dimension *k*: direction (k=1) ↔ subspace (1<k<d) ↔ full state
  (k=d), which mirror each other and differ only in *k*. Other carriers: neuron (basis-aligned
  axis), feature (sparse dictionary atom), attention pattern (head routing), circuit (subgraph),
  lens-map (residual→vocab), weights (parameter), representation geometry (global relational).
- **readout** — `mode · op · metric`, where **mode ∈ {observational, interventional}**, `op`
  is the operation (ablate / steer / patch / impose(do) / clamp / interchange / edit / scrub /
  — for pure observation), and `metric` is the scalar reported.
- **locus** — a position on the model **spine** (embed → [attn · resid · mlp · resid] × L →
  unembed → logits) + component + shape (point / head / subgraph / path / parameter / global).
  The layer *position* is a swept axis (content-addressed); the *shape* is fixed by the carrier.

### Finalized taxonomy table

Status: ● campaign · ○ registered, not in campaign · ◇ proposed (not yet implemented).

| Method family | Carrier (k / structure) | Readout — mode · op · metric | Locus | |
|---|---|---|---|---|
| **Linear activation subspace** | *direction k=1 ↔ subspace k>1 ↔ full state k=d* | | *point* | |
| caa | direction (mean-diff) | int · ablate/steer · effect / obs · — · alignment | point | ● |
| geometry_cone | direction (mean-diff + cone) | int · ablate · effect / obs · — · cone-angle | point | ● |
| linear_probe | direction (logistic) | obs · — · auroc / int · ablate · effect | point | ● |
| repe | direction (PCA) | int · ablate · effect | point | ○ |
| controlled_direct_effect | direction (mediator)* | int · impose(do) · mediated-fraction | point | ● |
| das | subspace, fixed k | int · interchange-patch · IIA | point | ● |
| boundless_das | subspace, learned k | int · interchange · IIA + k | point | ○ |
| activation_patching / causal_tracing | full state (k=d) | int · patch · restoration/effect | point (swept grid) | ◇ |
| **Neuron** | *basis-aligned axis, k=1* | | *point* | |
| neuron_attribution | neuron | int · ablate · effect / obs · grad · attribution | point | ◇ |
| max_activating_examples | neuron | obs · — · selectivity | point | ◇ |
| superposition_analysis | neuron | obs · — · interference | point | ◇ |
| **Feature (sparse dictionary atom)** | *learned overcomplete dict* | | *point* | |
| dictionary / SAE | feature | obs · — · reconstruction/sparsity / int · clamp · effect | point | ● |
| crosscoder | feature (cross-model) | obs · — · model-diff | point | ● |
| transcoder | feature (MLP) | obs · — · reconstruction | point | ◇ |
| **Attention pattern (head routing)** | *position × position distribution* | | *head* | |
| attention_to_trigger | attention pattern | obs · — · attention-mass on trigger | head | ◇ |
| attention_knockout | attention pattern | int · zero attn edge · effect | head | ◇ |
| qk_ov_analysis | attention pattern | obs · — · induction/copy score | head | ◇ |
| **Circuit (subgraph of sites + edges)** | *nodes + edges* | | *subgraph* | |
| circuit_discovery | circuit (components) | int · scrub · faithfulness | subgraph | ○ |
| path_patching | circuit (components) | int · patch edge · effect | subgraph | ◇ |
| eap / attribution_patching | circuit (components) | **int (approx)** · grad-attribution · attribution | subgraph | ◇ |
| sparse_feature_circuit | circuit (features) | int · patch · faithfulness | subgraph | ◇ |
| **Lens-map (residual → vocab)** | *projection to vocabulary* | | *path* | |
| logit_lens | lens-map (identity unembed) | obs · — · target-token rank/KL | path | ◇ |
| tuned_lens | lens-map (affine) | obs · — · target-token rank/KL | path | ◇ |
| direct_logit_attribution | lens-map | obs · — · logit contribution | path | ◇ |
| patchscopes | lens-map (activation decode) | int · patch-into-decoder · decoded text | path | ◇ |
| **Weights (parameter / MLP memory)** | *a parameter, off-stream* | | *parameter* | |
| rome_edit | weights | int · weight-edit · edit-success | parameter | ○ |
| memit | weights (mass edit) | int · weight-edit · edit-success | parameter | ◇ |
| **Representation geometry (global relational)** | *the whole point cloud* | | *global* | |
| cka / rsa | representation geometry | obs · — · similarity vs twin | global | ◇ |
| procrustes | representation geometry | obs · — · alignment residual | global | ◇ |
| **Control** | — | null baseline | — | |
| identity_measurement | — | null baseline | — | ● |

\* `controlled_direct_effect` is a cross-carrier **readout** (int · impose(do) · mediated-fraction),
not a peer method — see the refactor note below. It rides the direction row today but slides down
the carrier column (subspace / feature / circuit) as its mediator generalizes.

## The situation — why a method-model refactor is needed

CMT today models each interp recipe as a **monolithic registered "method"** (one opaque unit per
recipe). The taxonomy breaks that framing in two ways the refactor must reconcile:

1. **Some current "methods" are not peer methods.** `controlled_direct_effect` is a *readout*
   (an interventional impose-and-measure-mediated-fraction) that in principle applies to **any**
   carrier — it is currently mis-modeled as a sibling of `caa`/`das`/`dictionary`. The taxonomy
   wants `carrier`, `readout`, and `locus` to be **first-class, composable** dimensions, with a
   "method family" *composing* them — rather than each recipe being an atom.
2. **Several current recipes are the same family with tweaks/optimizations** (caa / geometry_cone /
   repe / linear_probe all operate on the **direction** carrier; the lens variants share the
   **lens-map** carrier). The taxonomy groups these; the code should reflect the grouping.

**What we need is a refactor of how interp methods are handled so that carrier / readout / locus
are first-class and a method family composes them.** *How* to do that — module structure, the
`InterpCfg`/registry shape, what stays an atom vs what decomposes — is for the interactive session,
**not** this doc.

**Identity caveat for that session:** interp nodes are content-addressed by their config
(`InterpCfg` = method + params). Anything that changes how a node is *addressed*
is an **intentional rehash** — regenerate + review the expand-golden per the identity-blanket rule
(AGENTS.md "Identity is guarded by ONE blanket"). Anything on **output / build-projection /
registry-metadata** is hash-invisible and leaves the tree byte-identical. The refactor will
straddle both; deciding which parts rehash is part of the interactive work.

## What we need from CMT

### A. Data — expose what we already compute (mostly CPU, hash-safe)

- **Taxonomy as a torch-free SSOT**, shared by the interp registry metadata and the snapshot
  builder so the two cannot drift. Grain: keyed on `(method_family, metric_name)`. Lives in the
  interp module.
- **The snapshot must surface the full per-measurement record**, not the collapsed single
  headline: per measurement — value, null_control, **delta = value − null_control**, layer, locus
  (component + shape), twin pairing, the taxonomy join, and the **kind-specific extras that already
  exist on disk** (e.g. rotation_rank, sparsity, reconstruction, model_diff, model_specific_features,
  direction_norm, auroc, and the dose-response curve). These extras also become **first-class
  per-method chart metrics** so the existing Chart tab picks them up.
- **Model depth (`n_layers`) recorded** — the one datum not knowable torch-free (it is read on the
  GPU and currently discarded). Stamp it at measurement emission; **backfill existing runs from a
  static `base_model → depth` map** (GPU stamp authoritative when present). Needed to draw the full
  spine for every model we have runs for. (`n_heads` / per-layer component counts follow the same
  way once attention/MLP methods land.)
- **Locus made explicit on emission** — residual is the implicit default today; make the component
  explicit so non-residual families self-place later.

### B. New data — new method families + all-layer coverage (needs GPU; Tom will run it)

- The 8 campaign recipes cover only the **point-carrier / residual-locus corner** of the taxonomy.
  The anatomy's other lanes (attention, circuit, lens, weights, full-state, neuron, geometry) stay
  **empty** until the ◇ families above are implemented and run. Implementing + running them is the
  substance of B.
- **All-layer coverage:** today every measurement lands at mid-stack only. We need measurements at
  **every layer** so the anatomy is a depth map, not one lit band. Layer is content-addressed, so
  each layer is a distinct node — this is a sweep-axis expansion, not a schema change.
- Tom will do the GPU work to generate this data. **Do not launch on a dirty tree** — commit first
  (standing rule). New families' nodes + the layer axis are **intended new addresses**, not a
  rehash of existing ones.

### C. Visualization (tom.quest — CPU, deploys independently)

- **New Anatomy tab** (Table / Chart / **Anatomy**): the model rendered **in series** — embed →
  [attn · resid · mlp · resid] × L → unembed → logits — **single model**, all lanes drawn even when
  empty (forward-compat), each measurement placed at its locus, encoded by carrier/mode (color) and
  delta (size/intensity) with the null shown; extras + the CDE curve tucked into the **side panel**.
- **Chart tab** picks up the new per-method extras + delta automatically via the schema-driven axes.
- Additive snapshot fields → **no schema-version bump**; the browser normalizer stays tolerant.

## Decisions (locked with Tom)

1. Taxonomy grain = `(method_family, metric_name)`.
2. `n_layers` backfill = static `base_model → depth` map + GPU stamp override.
3. Kind-specific extras exposed as first-class chart metrics: **yes**.
4. Taxonomy SSOT lives in the interp module (torch-free), shared with the registry metadata.
5. Scope of this to-do = **both A and B** (implementing agent + Tom); Tom runs the GPU work.

## Blocked / verify-at-implementation

- **Turing is down for the foreseeable future** → all GPU generation (B) and any live-artifact
  field verification are blocked until it returns. Design, the method-model refactor, the taxonomy
  SSOT, the data-exposure plumbing (A), and the viz (C) are all doable off-cluster.
- Verify on-cluster when Turing returns (the emission code is authoritative but confirm the edges):
  `linear_probe` populates `auroc` on every run; SAE emits `model_specific_features`; the exact
  extras present per method.

## Scope guard (hash safety)

- **A + C are hash-safe** (output / build-projection / registry-metadata / viz) — expand-golden
  byte-identical, no rebuild.
- **The method-model refactor, the new ◇ families, and the layer axis** introduce new or rehashed
  addresses — treat as intentional rehash / new nodes and regenerate + review the expand-golden.
  The boundary between hash-safe and rehashing is decided in the interactive session.
