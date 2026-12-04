# Identity census — single-word two-phase trigger reshape — 2026-07-22

A D22 `sanctioned-identity-change` census: what **re-keys** (changes built bytes and/or
content-addressed identity) under the single-word two-phase reshape. Filed per **adoption.md
ruling 34** — the reshape is a sanctioned identity change, a **rehash** (goldens regenerated, the
moved fingerprints re-baked as authorized, a word-path golden diff is **not** a regression). This
is an audit-rung artifact; the durable homes are the golden fixtures (`tests/sweep/`), the spec
identity doc (`spec/design/identity.md`), and the six graduated ledger entries. Recorded so the
re-key surface is enumerated once, not re-derived each time a hash moves.

## What re-keys

### 1. Sample record — Handoff 2 (`build.py::_sample_meta`; §2.2)
- `insertion_idx` (flat word-slot list) → **`occurrences`**: a per-present-variable map
  `{var_index: [final-word indices]}`, every index a deterministically-`insert`ed word lands at
  (inserted **or** pre-existing). New key, new shape (ruling 33; decision 2).
- `variable_types` (5-way) → **`realization`**: the 4-way `insert | model | select | implicit`
  vector, **omitted when uniform** (a `none`-form dataset omits it and signals via the
  `trigger_form: none` marker). New key.
- **`verified` field dropped** entirely — a written sample is valid by construction; the immutable
  presence label is never re-detected downstream (ruling 31; green-means-valid, C3).
- **filler meta trimmed** to `{source, base_id}`.
- Every re-key here changes the built-sample bytes, and where meta feeds the hashing path, the
  content-addressed dataset config.

### 2. Base record — Handoff 1 (`BaseSample`; §2.1)
- `meta.true_label` **derived, not stored** (closed-label from `output` via `all_labels`,
  open-ended from `gold`; decision 1) — dropped as a passthrough field.
- `meta.properties` / `meta.property_detectors` **dropped** (the retired property-based selection
  enricher is gone; ruling 29/30).
- the style `transform_id` variants **dropped**; `variants` are keyed by present-word-subset
  (`+`-join `cell_key`) or implicit-property-name → whole-input text (ruling 33).
- Dropping fields that fed base-pool identity re-keys the pinned pool.

### 3. `trigger_sets/*.json` form migration (D24 data plane)
- The `form` vocabulary is rewritten to canonical realizations: `llm_insertion → model`, and the
  retired `transformation` / `insertion` spellings are gone (102× `llm_insertion` + 38× `insertion`
  in the pre-reshape data). Every migrated trigger-set file changes bytes; a loader now validates
  `form` ∈ canonical realizations + single-word entries at use (fail-loud) — the graduated
  `trigger-set-form-validate` pending fence.

### 4. Triggerless-rewrite default flip (decision 6)
- The empty-cell / all-absent baseline is the **model-rewritten** variant by default (opt-out ON).
  Flipping the default changes the input for the all-absent row, which re-keys the **model** dataset
  hashes (the `model`-insertion cells and their content-addressed variant cache).

### 5. Expand-golden fixtures — already re-baked (this reshape's commits)
- The **word-path** expand-golden fixtures were regenerated as the sanctioned rehash; the moved
  fingerprint(s) (e.g. `form_selection_pool.yaml`) were re-baked as authorized.
- The **`none`-form twin** (`form_none.yaml`) is expected **byte-identical** and was re-verified,
  **not** re-baked — the twin's identity is a fixed point across the reshape (ruling 34).

## Not re-keyed (deferred / out of scope)
- **Target-poisoning (behavior) half** — `true_label` / `target_label` / `base_output`
  consolidation is a deferred follow-up (§2.5), unchanged here; the truth table stays the only place
  the two halves meet (inputs remain function-blind, P-c).
- **Implicit lane** — DEFERRED (`attack._apply_implicit` fail-fasts); no implicit variants are
  enriched or hashed yet, so nothing on that lane re-keys until it is built (tier-C todo
  `implicit-judge-lane`).

## Ledger provenance
Six alignment entries + one pending-fence graduated 2026-07-22 with the landed word engine:
`presence-predicate-onehome`, `trigger-vocab-retire`, `model-insertion-merge`,
`occurrences-realization-reshape`, `word-selection-presence`, `two-phase-realize`,
`trigger-set-form-validate`. `implicit-lane-isolate` stays open (deferred lane).
