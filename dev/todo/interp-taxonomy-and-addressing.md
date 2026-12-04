# Interp + scan taxonomy + addressing refactor — PLAN (v3)

**Status:** PLAN (intent doc, worked interactively with Tom). Does NOT implement.
**Supersedes:** `dev/todo/interp-anatomy-and-method-taxonomy.md`.
**v3 (2026-07-04, Tom-ratified):** the **method ↔ recipe swap** — *method* = the named, parameterized, REGISTERED runnable, attributed to papers/repos (papers have methods sections); *recipe* = the abstract parameter-free coordinate (CMT jargon, no on-disk form). The v2 `InterpMethod → InterpRecipe` rename is **CANCELED** — the live code (`InterpMethod`, `InterpCfg.method`, the `interp.method:` sweep axis, the AGENTS.md invariants) already says method; the swap converges the plan onto the code. Coordinate dims renamed to match the plain gloss *what it reads · how it engages · the number it produces · where in the model*: **`unit · operation · metric · locus`** (`carrier → unit`, `locus_shape → locus`; registries `UNITS`/`LOCI`; taxonomy class `Coordinate → Recipe`). Rejected for the unit slot: `structure` (collides with the repo's core "expression structure"), `substrate` (engine), `target` (target_behavior/rate), `form` (trigger_form), `site` (engine `Site` is the finer, layer-pinned address).
**Delivery:** ONE PR at the end (landed from this worktree branch), but **commit frequently** — each commit green (`uvx mypy --no-incremental` Success + `pytest -m "not gpu"`). Byte-identical commits first, the single rehash commit last.
**"Why" citations:** always `spec.md`, never this to-do.
**Blocked:** GPU work (new families, all-layer coverage) needs Turing (DOWN) → §9.

---

## 1. What we are doing (and why)

We are turning each interpretability/scan **method** from an opaque atom into a method that **declares a taxonomy coordinate — its recipe** — so the code, the identity, and the visualization all understand *what the method reads and how*, and so the map grows cleanly as we add layers, units, and kinds.

- **A shared taxonomy vocabulary** (`cmt/methods/taxonomy.py`, torch-free) names the composable dimensions: **unit** (what it reads — the structure engaged), **operation** (how it engages), **metric** (the number it produces), **locus** (where on the model/data). A **recipe** is a coordinate `(unit · operation · metric · locus)`; a **method** realizes a recipe with a name + `default_params`.
- **Operation is first-class and always present**, with `mode ∈ {observational, interventional}` a *derived tag*, not a free axis. There is no null (`"-"`) operation, and no `correlate`/`observe` — correlation is a **metric**; "observe" is vacuous (§3).
- **Scan joins the same pattern** — its methods declare data-side recipes (lexical/embedding/text units, observational ops, dataset locus). `method_family` becomes a real cross-kind column (was scan-only, `"-"` on interp).
- **Layer becomes a first-class content-addressed axis** on `InterpCfg`, carrying a model-independent **policy token** (`"mid"`/`"frac:0.4"`/`0`/`"all"`/pinned int) — the one authorized rehash.
- **The full per-measurement record is exposed** on the read side additively (extras already on disk + a `delta = value − null_control`), fixing the hardcoded-headline bug. No `SNAPSHOT_SCHEMA_VERSION` bump.
- **A live twin-pairing bug is fixed first** (`stages/interp.py` mis-keys `twin_hash`). *(Status: ALREADY LANDED on master via canonical-homes Phase 1b, `4b9dc36` — §8 commit 1 becomes verify-and-skip.)*
- **Shared method plumbing collapses** into a new `cmt/methods/base.py` LCA.
- **Methods stay monolithic atoms** that *declare* a recipe — no `run()` rewrite, no unit execution registry. The Anatomy viz (separate repo) and new GPU families are downstream/blocked.

### The four locked decisions

1. **Vocabulary ladder `family → recipe → method → node`** (one word per level; the v3 Tom-ratified SWAP). The registered runnable is a **method** — the paper-attributed level — that declares the abstract **recipe** (coordinate) it realizes. `InterpMethod` keeps its name; the v2 rename is canceled.
2. **Operation always-present, mode-as-derived-property.** Readout = `operation · metric`. No `"-"` op; `correlate` is a metric; `observe` is dropped as vacuous.
3. **Layer-in-address rehash.** Promote `layer` from a free-form `params` key (default `null`, resolved post-hash) to a first-class `InterpCfg.layer` policy token. Regenerate the expand-golden.
4. **Method/recipe disambiguation** — coordinate, no params → **recipe**; named + `default_params` + registered → **method**; unit bucket → **family**; on-disk instantiation → **node**.

---

## 2. Vocabulary ladder (cross-kind: interp AND scan)

| level | one word | what it is | home |
|---|---|---|---|
| **family** | `MethodFamily` | unit-keyed BUCKET of methods (e.g. "linear activation subspace"; scan: "lexical", "embedding"). SSOT keyed `(method_family, metric_name)`. | `methods/taxonomy.py` `FAMILIES` |
| **recipe** | `Recipe` | abstract coordinate `(unit · operation · metric)` at a locus. Parameter-free. | `methods/taxonomy.py` `Recipe` (frozen, no on-disk form) |
| **method** | `InterpMethod` / scan method | NAMED, parameterized realization (fit-variant + `default_params`), registered + runnable — the level attributed to papers/repos. | the per-kind dispatch registries |
| **node** | the `interp+` / `scan+` dir | method pinned to params + layer, content-addressed; hashed config is `InterpCfg`/`ScanCfg`. | `output/…/interp/…` |

**Disambiguation test:** coordinate, no params → recipe · named+params+registered → method · unit bucket → family · on-disk → node.

**Worked example (direction family):** `caa`/`repe` = same recipe (mean-diff/pca direction · `probe`or`mean_ablate` · effect), different fit preset; `geometry_cone` = same family, `project_out` op; `linear_probe` = same family, *observational* (`probe` · auroc). Four methods, one family, distinct recipes.

---

## 3. The taxonomy vocabulary (`cmt/methods/taxonomy.py`, NEW, torch-free)

The single home for the cross-kind vocabulary + SSOT. Imports only stdlib/typing — **no torch, no engine** (so scan, which is engine-free, can reach it).

| symbol | shape | notes |
|---|---|---|
| `OpMode` | `Enum{OBSERVATIONAL, INTERVENTIONAL}` | derived tag on an operation, never authored per-method |
| `OPERATIONS` | `dict[str, OpMode]` | interventional: the 11 `INTERVENTION_OPS` names. observational: `probe`, `reconstruct` (used today) + `decode`, `attention_read`, `gradient_attribute` (◇ families) + scan's `lexical_count`, `embed_probe`, `guard_classify`. **No `correlate`, no `observe`, no `"-"`.** |
| `UNITS` | `frozenset` | interp: `direction, subspace, feature, circuit, weights, full_state`. scan: `lexical, embedding, text`. |
| `LOCI` | `frozenset` | interp: `residual_point, attn_head, mlp, edge_set, sae_feature, weight_matrix`. scan: `dataset`. |
| `Recipe` | frozen `(unit, operation, metric, locus)` + `.mode` (= `OPERATIONS[operation]`) | the coordinate; no on-disk form |
| `FAMILIES` | `dict[str, MethodFamily]` | sectioned by kind (interp + scan families) |
| `TAXONOMY` | `dict[(method_family, metric_name), Recipe]` | **the SSOT**, shared by registry metadata + snapshot |
| `HEADLINE_FIELD` | `{EffectMeasurement:effect_size, Dimensionality:dimensionality, Circuit:faithfulness, Alignment:iia}` | fixes the `tidy.py:612` hardcode |

**Operation home split (why the vocabulary is here, not in the engine):** operation *names + mode tags* are torch-free and needed by interp + defenses + **scan** — whose LCA is `cmt.methods`, not `cmt.engine` (scan ⊥ engine). The interventional **callables** stay in `cmt/engine/primitives.py` (`INTERVENTION_OPS`); a **conformance test** asserts `set(INTERVENTION_OPS) == {n for n,m in OPERATIONS.items() if m is INTERVENTIONAL}` (engine is below `cmt.methods` and cannot import up, so the binding is a test, not an import — the map's sanctioned "share vocabulary from below + conformance test" pattern).

**`mode` is derived:** `is_interventional(op):= OPERATIONS[op] is INTERVENTIONAL`. Methods never author a mode.

---

## 4. Canonical homes (what / where / why / tier)

Tiers: **S** structural derive · **L** import-linter · **T** invariant test · **P** projection-only (hash-invisible).

| home | owns | why here | tier |
|---|---|---|---|
| `cmt/methods/taxonomy.py` **(new)** | the §3 vocabulary + SSOT | LCA of interp+scan; torch-free so scan reaches it | S / T |
| `cmt/methods/base.py` **(new LCA)** | `EVAL_FAMILIES`, `ACCESS`, `Mitigation` payload view, `validate_family_artifact`, shared `_require` | kills the restatements mirrored in `interp/base.py`; LCA of defenses/interp/scan | S / L |
| `cmt/engine/primitives.py` | `INTERVENTION_OPS` callables (unchanged) | model-internal; bound to `OPERATIONS` by test | T |
| `cmt/engine/backend.py` | `+ WhiteBox._hidden_size`, dedup `_num_layers` re-reads, route `activation_labels` | map §H | S |
| `cmt/methods/interp/` methods + `base.py` | 4 declared recipe attrs on `InterpMethod` (`unit/operation/metric/locus`; no rename — v3) | decision #1 | S / T |
| `cmt/methods/scan/` methods + infra | scan methods declare their data-side recipe; families registered into `taxonomy.FAMILIES` | decision (incorporate scan) | S / T |
| `cmt/config_levels.py` `InterpCfg` | `+ layer` (hashed), `+ unit/operation` (drop-when-default) | decision #3 | S + golden |
| `cmt/analysis/tidy.py` | **bug-fix only**: headline via `HEADLINE_FIELD`; derive interp columns from the `Measurement` type (not a hand-list) | tidy is the projection SSOT | P |
| `cmt/analysis/outcomes.py` | export `DETECTOR_METRIC_KEYS`/`RECONSTRUCTOR_METRICS` (map §G) | one home both tidy+snapshot route through | S |
| `cmt/tom_quest/` | read-side reshape; **static `base_model→depth` backfill map**; `interp_taxonomy` re-export | display fold is the depth-map consumer — **analysis stays out of it** | P |

**Stays split (the kind boundary):** interp `NEEDS`/`InterpContext`/`MEASUREMENT`; defense `INFO_DEMANDS`/`DefenseContext`; scan `ScanContext`; the three dispatch registries. The taxonomy is shared vocabulary; the *epistemic* machinery is not.

---

## 5. `InterpCfg` + the layer rehash (decision #3)

```python
class InterpCfg(TypedDict):
    method: str
    contract: str
    params: dict[str, Any]
    layer: int | str # NEW, ALWAYS HASHED — pinned int OR policy token
    eval_family: NotRequired[str] # unchanged (drop-when-terminal)
    unit: NotRequired[str] # NEW, drop-when-default (elided at the method's declared unit)
    operation: NotRequired[str] # NEW, drop-when-default
```

- **`layer` = a model-independent POLICY TOKEN**, not the resolved integer: `"mid"`→`num_layers//2`; `"frac:0.4"`→rome_edit; `0`→identity; `"all"`→sweep-then-best; pinned int for a specific layer. Known at torch-free expand time; resolved in `run()` via one generalized `resolve_layer(ctx, token)` (retires `rome_edit`'s inline `0.4·L` + `identity`'s hardcoded 0 + the copy-pasted `params["layer"] or resolve_layer`).
- **Why it re-keys (unavoidable):** today the address carries `params.layer = null`; promoting to a top-level key changes the hashed dict shape, and the resolved mid-stack integer is model-dependent so there is no fixed default to elide. This IS decision #3's authorized rehash.
- **`unit`/`operation` are drop-when-default** — byte-identical at the method's declared recipe (elided in `materialize_interp_config` like `eval_family`); earn a new address only when a sweep genuinely varies them. `metric`/`locus` stay projection-only.
- `InterpCfg` stays `projected=True, in_chain=False`. Slug gains a `+L{layer}` fragment (cosmetic).

---

## 6. Scan changes (incorporate the same pattern)

- Each scan method declares a `Recipe` from the shared `taxonomy.py` (data-side unit + observational op + metric + `dataset` locus). Exact values by reading the methods; expected: `rare_token` → `lexical · lexical_count · auroc`; `hidden_state_probe` → `embedding · embed_probe · auroc`; guard/input-classifier → `text · guard_classify · auroc`.
- Scan families register into `taxonomy.FAMILIES`; `method_family` becomes populated for scan AND interp (was `"-"` on interp at `tidy.py:604`) — one shared cross-kind column (resolves Q2).
- Scan reads only the **observational** subset of `OPERATIONS` (never the interventional callables) — respects scan ⊥ engine.
- Detection metric routing goes through the §G `DETECTOR_METRIC_KEYS` export (kills the `snapshot.py` re-spelling for scan too).

---

## 7. Read-side exposure (additive, hash-invisible — §4 tiers P)

- **Headline fix** — `tidy.py:612` `effect_size` → `HEADLINE_FIELD[kind]` (un-nulls Dimensionality/Circuit/Alignment). Projected values change (null → real); safe re-tidy, no golden touched.
- **Full record** — long-form rows per on-disk extra (`auroc`, `rotation_rank`, `sparsity`, `reconstruction`, `model_diff`, `model_specific_features`, `direction_norm`, `faithfulness`, `iia`, …) + a `delta = value − null_control` companion; derived dot-free `unit`/`operation`/`locus`/`is_interventional`/`method_family` columns (excluded from cuts → no key change).
- **Depth** — stamp `n_layers` at emission (authoritative projected field); the static `base_model→depth` backfill lives in `cmt/tom_quest` for old runs (graceful degrade for an unmapped model). **Analysis is not modified for depth.**
- **Snapshot** keys `_interp_rollup` on `(method_family, metric_name)` via `taxonomy`; `SNAPSHOT_SCHEMA_VERSION` stays 1.

---

## 8. Identity / hash — one rehash, one PR, commit frequently

**Byte-identical (expand-golden unchanged — that IS the proof):** the twin-pairing fix, `methods/base.py`, `methods/taxonomy.py`, the declared recipe attrs on `InterpMethod`, scan recipes, all read-side exposure, and `unit`/`operation` at their defaults. Base chain, twins, defenses, scan, ppl nodes all unchanged.

**The one authorized rehash (last commit(s), one golden regen):** `InterpCfg.layer` promotion re-keys every interp node; bundle with the three already-sanctioned re-bakes — CDE terminal→runtime, `engine/dictionary.py` slug lowercase, GSM8K `normalize_number` — into ONE `EXPECTED_INTERP` regeneration, one `AUTHORIZED RE-BAKE` line per changed node. No frozen-hex pins (AGENTS.md "one blanket").

**Commit order within the single PR:**

| # | commit (each green) | rehash? | status |
|---|---|---|---|
| 1 | `stages/interp.py` twin-pairing fix → route through `metrics.primary.{primary_inference, primary_scoring}`; fail-loud — **ALREADY LANDED on master** (canonical-homes 1b, `4b9dc36`): verify, then skip | no | ✅ (master) |
| 2 | `cmt/methods/base.py` LCA; retire `interp/base.py` restatements; graft §H engine dedups | no | ✅ (via canonical-homes merge) |
| 3 | `cmt/methods/taxonomy.py` (vocabulary + SSOT + `OPERATIONS` + `HEADLINE_FIELD`); conformance test vs `INTERVENTION_OPS` | no | ✅ `936ed42` |
| 4 | declared recipe attrs (`unit/operation/metric/locus`) on `InterpMethod` (no rename — v3) + registry-build validation + coverage test | no | ✅ (families branch) |
| 5 | scan methods declare recipes; register scan families; shared `method_family` | no | ✅ `f5040b1` |
| 6 | read-side: headline fix (`HEADLINE_FIELD`), `method_family` cross-kind, derived `unit`/`operation`/`locus`/`is_interventional` columns — the RESHAPE-SAFE subset | no (P) | ✅ `5f6e4c8` |
| 6b | read-side reshape-BEARING additions (extras + `delta` rows, `n_layers` stamp, tom_quest depth, `_interp_rollup` rekey) — needs an `metric_role` auxiliary-row marker first | no (P) | ⏳ → commit-7 to-do Part B |
| 7 | **`InterpCfg.layer` policy-token axis + drop-when-default unit/operation + sweep layer axis + generalized `resolve_layer`; regenerate golden (re-check CDE/dict-slug/GSM8K vs master)** | **YES** | ⏳ → commit-7 to-do Part A |

Commits 5 + 6 landed byte-identical / projection-only (the expand-golden stays
byte-identical — verified). The remaining rehash (7) **and** the reshape-bearing read-side
work deferred from 6 (6b) are specified in **`dev/todo/interp-taxonomy-commit7-layer-rehash.md`**
(Part A = the rehash needing Tom's fingerprint-diff review; Part B = 6b, hash-invisible but
needing the coordinated auxiliary-row reshape). Then open the one PR; review the fingerprint
diff as part of it.

**Coordination:** the parallel canonical-homes effort HOLDs its Phase 2 (`methods/base.py`) + Phase 3 (the `reeval_chain` rename + the same three bundled re-bakes) pending Tom's reconciliation with commits 2 and 7 here — see `dev/handoff/canonical-homes-finish.md`. Its Phase 1b already delivered commit 1.

---

## 9. Blocked / open / verify

**New ◇ families — IN SCOPE (code lands in this PR; the GPU sweep RUN waits for Turing).** The engine substrate for the non-residual units ALREADY EXISTS — `sites.py:72` supports `attn_head_out`/`attn_pattern`/`mlp_in`/`mlp_out`/`edge`/`sae_feature`/`lens_readout`/`weights` with dedicated capture leaves (`backend.capture_attn_pattern`/`capture_lens_readout`/`capture_sae_feature`) + the `patch`/`edge_restrict`/`rotate_swap`/`feature_substitute`/`weight_orthogonalize` ops — so the families are mostly NEW METHODS over existing leaves, implementable off-cluster now. Detailed, repo-grounded per-family plans live in the companion doc **`dev/todo/interp-families-implementation.md`** (full-state patching, neuron, feature/transcoder, attention, circuit, lens, weights/memit, representation geometry). New-family methods are ADD-ONLY new addresses (not a rehash). Each new GPU number keeps the INTERP HARD RULE (paired CPU mechanical test + null-collapsing control). All-layer sweeps (`layer:[0..N-1]`) authored per model depth.

**Anatomy viz (Phase D):** tom.quest display repo, over the §7 snapshot payload; independent, hash-safe; not in this PR.

**Locked (Tom, this session):**
1. **Observational-op set = `probe`/`reconstruct` (used) + `decode`/`attention_read`/`gradient_attribute` (◇) + scan `lexical_count`/`embed_probe`/`guard_classify`.** `correlate`/`observe` dropped. Any finer split (e.g. `logit_lens` vs `decode`) is decided at family-implementation time in the companion doc.
2. **One shared `cmt/methods/taxonomy.py`**, entries sectioned by kind (not per-kind sub-modules).
3. **Depth-backfill map lives in `cmt/tom_quest`** (display), not analysis.
4. **(v3) The method↔recipe swap + `unit · operation · metric · locus`** — ratified 2026-07-04; absolute across CMT (docs, spec, AGENTS.md, code).

**On-cluster checklist (deferred):** golden hash-correctness on the live tree; per-layer sweep materializes N distinct nodes; `linear_probe` populates `auroc` / SAE emits `model_specific_features`; twin pairing joins 1:1 after commit 1; re-tidy live tree shows non-null headlines for the 3 fixed variants; migrate/re-address the on-disk interp tree for the layer rehash (see MEMORY `output-tree-unification`).

**Canonical-home-map flags (for that map's owner):** the OPERATION *vocabulary* moves to `methods/taxonomy.py` (not engine §H) because of scan ⊥ engine — engine keeps only the callables; confirm §I's moved set includes `Mitigation`/`validate_family_artifact`; `method_family` is now cross-kind.

---

**Net:** one authorized rehash (layer + 3 bundled re-bakes), landed as a single PR built from frequent green commits; everything else byte-identical or projection-only. Unit/operation/locus become a shared torch-free vocabulary reachable by interp + scan + defenses; scan joins the ladder; the live twin-pairing corruption is already fixed on master; analysis is touched only for one headline bug-fix; methods stay atoms that declare a recipe.
