# Canonical-home implementation & enforcement — execution plan

Driving checklist for the one-pass refactor. Companion docs: the home map
(`dev/canonical-home-map.md`, the per-home target + current-state) and the audit
(`dev/handoff/ssot-divergence-audit-2026-07-04.md`, file:line evidence). Executed by delegated
workflows, one per phase, each verifying green before returning.

## Settled decisions

- **Rename** the hashed field `eval_family` → **`reeval_chain`** (values `terminal`/`standalone`/`runtime`
  unchanged). It names *what re-evaluation chain the node induces* (the counterpart to `output_contract`).
  Re-keys every defense node + standalone/runtime interp node → lands in the single rehash (Phase 3).
- **Enforcement ladder**: S structural (mypy Enum/derive-from-registry) · L import-linter-style contracts,
  **hand-rolled** (no `import-linter` dep — it can't express lazy-import-at-runtime or self-registration
  rows, and would be a 2nd home for boundary rules) · T invariant test (derivation-equivalence + confinement,
  the load-bearing-test family) · P periodic (the `canonical-home-audit` skill).
- **Ratchet**: a machine-readable `HOMES` registry in `tests/guards/canonical_homes.py` is the SSOT; the
  human map is **generated** from it (`dump_home_map`); a **meta-guard** asserts every registered home has a
  live guard; a **map-derivation** test keeps registry↔spec in sync. **A home is registered only once its
  home is clean** (register-when-fenced) — the registry GROWS phase by phase, so the suite stays green.

## Verification gate (every phase)

- **CONFIRMED local runner (Windows, no conda):**
  `PYTHONPATH=. uv run --no-project --with pytest --with numpy --with pyyaml --with scipy --with polars
  --with pandas python -m pytest -m "not gpu" -q`  ·  `uvx mypy --no-incremental` (Success = 350 files).
- **Local limitation:** torch / matplotlib / tqdm are absent on this box, so the torch-dependent
  engine+interp numeric tests (grad, measure_patch, rotate_swap, set_ablation, edge_restrict,
  interp_circuit, crosscoder, das, dictionary), the plot tests, and the datagen entrypoints CANNOT run
  here — they defer to a compute node / GPU acceptance. **mypy (structural, all 350 files) is the broad
  net that covers them**; a phase is GREEN when mypy = Success, the CPU-testable suite passes, the golden
  is byte-identical, and the new guards pass. Each phase LISTS the torch-deferred tests it touched.
- **Two pre-existing baseline failures** (fail identically on the clean tree, NOT ours):
  `test_bb_defense::test_inference_resolve_points_at_mitigated_full_and_sanitized`,
  `test_bb_base_generation::…byte_equal`.
- **`tests/test_bb_expand_golden.py` byte-identical through Phases 0–2**; re-baked exactly once in Phase 3.
- Never leave the tree red. If a phase can't reach green, STOP and report the blocker — do not commit red.

## De-risked phase order (identity-safe first, cosmetic reorg last)

### Phase 0 — Enforcement scaffolding (identity-safe)
Stand up the ratchet infrastructure; register ONLY already-clean homes so the suite is green from the start.
- `tests/guards/home_guards.py` — AST helpers: `defining_files`, `assert_defined_once(symbol, home_file)`,
  `assert_call_confined(name, allow)`, `assert_derives(consumer_iter, registry_iter)`.
- `tests/guards/canonical_homes.py` — the `Home` dataclass + `HOMES` seed (the ✅ clean homes only) +
  `dump_home_map(HOMES) -> str`.
- `tests/guards/test_bb_canonical_homes.py` — parametrized guards over `HOMES`; `test_home_is_guarded`
  (meta-guard); `test_registry_matches_map` (derivation vs the map's home names).
- Fold the `test_bb_import_boundary.py` DAG contracts into `HOMES` as tier-L rows (keep the test; reference it).
- GATE: full non-gpu suite + mypy green; expand-golden byte-identical.

### Phase 1 — Consolidations (identity-preserving; each born-fenced)
Route inline copies through their homes; add each home's guard + `HOMES` entry as it is cleaned.
- **1a (read-key, do first):** `stages/interp.py` + `judge_val/build_eval_set.py` → `primary_scoring`/
  `primary_inference`. Guard: confinement + existing `test_bb_primary`.
- **1b (CDE family):** replace `_sentinel_of` at `interp/cde.py`, `interp/circuit_discovery/interp.py`,
  `defenses/badllm_tg`, `defenses/iclscan` with `make_behavior(cfg).derive_keywords()[0]` / gated
  `ctx.target_sentinel()`; add gated `target_keywords()` for the full-list case. Fix the substring
  emission-match (`rome_edit`, `badllm_tg`, `iclscan`) → whole-token via `engine.measure`. Guard: defined_once.
- **1c:** `read_config`/`read_done` (tidy.py, identity.py — 31 sites); `context_data.activation_labels`
  + `require_both_classes` (6+ interp sites); `emit_score_detector` (iclscan/clibe/_identity); create
  `backend._hidden_size` + route the layer/hidden readers; create `presence_row_key` + route 13 sites;
  `split_base_model` (tree/dictionary/crosscoder).
- **1d:** GOAL_KINDS hard-coded `kind==` branches → `GoalKindSpec` hooks (`steps_fn`/`pre_ensure`/
  `side_goals`, `by_kind={k:[] for k in GOAL_KINDS}`). Guard: no kind-name literals in expand/runner.
- **1e:** `base_samples_dir()` root in datagen (~15 sites); `plantedness`/`asr_ftr`/`arity` re-inlines
  (digest/forge_launch/y_frame); the `before−after` drop helper + `DEFENSE_NONE` (rq4 — fixes the
  `"none"`/`"(none)"` drift); `tuning` `name==` branches (forge_launch/prune) + LoRA target-module set;
  `plant_gate_eligible_judges()` + `is_model_backed()` predicates; exported `DETECTOR_METRIC_KEYS`/
  `RECONSTRUCTOR_METRICS`; outcome/metric-name tuples.
- GATE each sub-batch: green + expand-golden identical + new guards pass.

### Phase 2 — Relocations (kill restatements; each with a defined-once guard)
- Create `cmt/methods/base.py` (LCA of defenses/interp/scan); move `EVAL_FAMILIES`/`ACCESS`/the
  `Mitigation` payload view/the shared `_require` there; delete the `interp/base.py` restatements; all
  kind-bases import from it. (Python-symbol level only — the serialized field rename is Phase 3.)
- Lower the shared filler-pool read into an engine-free shared methods-base helper; `defense_infra` +
  `scan/infra` wrap it; conformance test.
- Relocate the verdict first-token parse to a torch-free shared judge-parse module (`judges` + `scan`).
- Relocate the benign-refusal corpus and the dataset-lineage nav seam to single homes.
- GATE: green + expand-golden identical + the audit's sanctioned-restatement set is now empty.

### Phase 3 — The one rehash (identity-affecting; single expand-golden re-bake)
- `eval_family` → `reeval_chain` serialized field rename (config schema + writers + readers + slug + tidy).
- CDE `terminal` → `runtime`: the interp method emits an `intervention.pt`; the runner nests
  inference+scoring; the measurement drops the inline emission readback (scored by the nested node).
- `dictionary.py:364` route through `tree.build_slug` (`L6`→`l6`).
- GSM8K gold via `normalize_number` (`samples.py:286`).
- Regenerate `test_bb_expand_golden.py`; review the per-node fingerprint diff; commit as `AUTHORIZED RE-BAKE`
  with a one-line why per changed node class. (GPU acceptance of the CDE runtime change → Turing, before
  the campaign resumes — NOT in this session.)

### Phase 4 — Ratify (docs; identity-safe)
- Migrate the discipline + the map into `spec.md` (new section); make the map generated from `HOMES`;
  update `AGENTS.md` to cite the spec section instead of the `dev/` draft; add the three guard files to the
  load-bearing-tests list; note the audit skill as the tier-P backstop (schedule out-of-band).

## Re-baseline ledger (GPU acceptance — hash-invisible recorded numbers that MOVE)

- **P1a/1b (whole-token emission match):** `rome_edit` localization `_sentinel_rate` (orig + function-False
  twin), `badllm_tg` `reconstruction.json` elicitation_rate/recovered_trigger, `iclscan` `detection.json`
  detection_rate/amplification/suspicion — substring→whole-token changes these non-hashed values.
- **P1b (CDE/circuit now run on jailbreak/refusal):** `_sentinel_of` no longer raises for non-`all-to-sentinel`
  behaviors, so CDE/circuit_discovery now emit non-null measurements where before there were none.

### Phase 5 — Test reorg (identity-invisible; last, standalone)
- Move `tests/test_bb_*.py` into plane subdirs mirroring the map: `tests/{core,pipeline,judges,metrics,
  engine,methods,sweep,analysis,facades,guards}/`; shared fixtures at root/`_fixtures/`. Add `__init__.py`
  per subdir; fix `__file__`-relative repo-root depths (e.g. import_boundary's `.parent.parent`); confirm
  full collection + green. Pure cosmetic — no artifact changes.
