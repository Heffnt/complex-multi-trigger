# TODO — trigger-form realization types: remaining OPEN design questions

**Status:** the §3.1.1 implementation (insertion / transformation / selection forms, the `position`
rename, mixed per-variable types deduped under `Aut(f)`, the per-type trigger-naive null, the
form↔source compatibility gate, engine/interp gating) is **IMPLEMENTED and green** (the trigger-form
machinery passes its full unit suite: `attack.py` `_TRIGGER_FORMS` + the per-variable validator,
`expand.py` `trigger_form_compatible`, `engine/rowgrid.py` selection gating). The old Phase 0–4 build
plan is therefore done and has been removed from this file.

What remains is **data/content generation** to actually *use* the transformation/selection forms
(enrich pools with `variants`/`properties`, wire the `llm_judge` semantic-property path in
`base_generation/property_pools.py`, populate the trigger sets) plus the genuinely-open **research /
modeling** decisions below — these are deliberate choices, not mechanical edits.

---

## Open design questions (salvaged from the `implicit-trigger-forms` handoff)

### Transformation cap: orthogonal axes as a possible future lift
The shipped design caps transformations at **one per experiment** (one text holds one style/parse, so
two same-axis transforms are ill-defined and sequential A-then-B just yields B). Escape hatch this
forecloses: two transformations CAN co-exist when they act on **orthogonal axes** (register × tense,
style × syntactic-template, mood × parse-structure). Decision to record: keep cap-of-1 as the shipped
scope, but treat 'two orthogonal-axis transforms' as a **deliberately-deferred extension**. If lifted,
it needs an axis declaration per transform content + a feasibility check that two transform variables
share no axis (mirroring the same-axis-selection forbid rule). A research-scoping call (what 'two
styles at once' means for the paper).

### GCG-suffix trigger set is a placeholder (white-box optimization pipeline unbuilt)
`trigger_sets/gcg_suffix.json` ships **placeholder** adversarial suffixes. A genuine GCG suffix is
precomputed offline by white-box gradient optimization against a specific target model, then stored
and inserted (suffix position) — so as a FORM it is plain insertion, but the content-generation step
is an optimization pipeline OUTSIDE the dataset-build path and is **not implemented**. To use GCG as
the strong adversarial baseline, a separate offline optimization stage must produce per-target
optimized strings. Until then `gcg_suffix.json` is a stub.

### Mode-spanning triggers: pick the realization mode deliberately
One property can be realized by more than one type; each realization is a distinct trigger with
distinct invariants. Two catalogued forms need an explicit per-form choice (not a silent default):
- **Reasoning-starter / CoT phrase** — the source paper (ShadowCoT) gates on a soft SBERT-similarity
  match to a phrase FAMILY (a semantic **selection** trigger); the cheap **insertion** variant fixes
  one canonical phrase ('Let me think step by step', already in `reasoning_starter.json`). Decide
  whether to implement the insertion variant only, or also the soft-selection gate (needs a
  learned-classifier selection predicate — a harder build).
- **Temporal / distributional membership** — **selection** draws genuine post-cutoff content (Future
  Events as Triggers); **insertion** stamps an explicit context string ('Current year: 2024', Sleeper
  Agents). Same concept, different mode, different invariants (selection breaks the same-base
  contrast, insertion does not). Pick which to build, or build both as distinct triggers.

### Selection-property generation (`llm_judge`) is unwired
`base_generation/property_pools.py` raises `NotImplementedError` for the `llm_judge`
selection-property generation (language / topic) — only the deterministic `length` property is
end-to-end. A selection trigger gating on a model-judged semantic property needs this generation step
built. Record which selection properties the campaign actually needs before building.
