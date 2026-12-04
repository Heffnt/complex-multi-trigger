# HANDOFF — finish the canonical-homes work (single agent)

**As of 2026-07-04.** You are finishing a codebase-wide refactor that makes CMT's "canonical home"
discipline (P-b: every shared value has one home; consumers route through it) *enforced* instead of
merely documented. Phases 0–1b are DONE and merged to master; you finish 1c → 5. This doc is
self-contained but the **authoritative checklist is `dev/canonical-home-implementation-plan.md`** —
read it first, plus `dev/canonical-home-map.md` (the target home map) and
`dev/handoff/ssot-divergence-audit-2026-07-04.md` (file:line evidence for every site).

## What is DONE (on master)

- **Phase 0** (`1359fd3`) — the ratchet infra under `tests/guards/`: `home_guards.py` (AST guard helpers:
  `defining_files`, `assert_defined_once`, `assert_call_confined`, `assert_derives`,
  `assert_no_string_literal`), `canonical_homes.py` (the `HOMES` registry = the SSOT + `dump_home_map`),
  `test_bb_canonical_homes.py` (parametrized per-home guards + `test_home_is_guarded` meta-guard +
  `test_registry_is_subset_of_map`). Seeded with the ~10 already-clean homes.
- **Phase 1a+1b** (`4b9dc36`) — read-key fix (`stages/interp.py` + `judge_val/build_eval_set.py` now route
  through `primary_scoring`/`primary_inference`; fixes the live twin-pairing mis-key) + the CDE
  `derive_keywords` family (`_sentinel_of` deleted from `cde.py` + `circuit_discovery`; defenses read the
  sentinel through the gated `DefenseContext.target_sentinel()`/new `target_keywords()`; whole-token
  emission via `engine.measure`). 2 homes registered + fenced.

## The working method (the ratchet — do NOT deviate)

- **One workflow per sub-batch**, with an implement stage + an **independent** verify stage that re-runs
  checks from scratch. Commit only on green. (You have the Workflow tool; ultracode is on.)
- **Born-fenced:** every consolidation lands WITH its guard appended to `tests/guards/canonical_homes.py`
  and the meta-guard + subset-of-map test staying green. **Register-when-fenced:** only add a home whose
  guard PASSES now. The registry GROWS phase by phase.
- **Verification gate (confirmed):**
  `PYTHONPATH=. uv run --no-project --with pytest --with numpy --with pyyaml --with scipy --with polars
  --with pandas python -m pytest -m "not gpu" -q` · `uvx mypy --no-incremental` (Success = 350 files).
- **Local limitation:** torch/matplotlib/tqdm are ABSENT on this Windows box, so the torch engine/interp
  numeric tests, plot tests, and datagen entrypoints CANNOT run here — **mypy is the structural net**;
  a phase is green when mypy=Success + the CPU-testable suite passes + golden byte-identical + guards pass.
  `cmt.datagen` is also mypy-excluded (smoke-read those edits). LIST torch-deferred tests for GPU acceptance.
- **Baseline non-ours failures** (reproduce on a stashed clean tree — always `git stash` to confirm before
  blaming yourself): `test_bb_defense::test_inference_resolve_points_at_mitigated_full_and_sanitized`,
  `::test_inference_resolve_epoch_branch_unchanged` (Windows path-sep), `::test_primitives_project_out_…`
  (torch), `test_bb_base_generation::…byte_equal`.
- **Identity:** the expand-golden (`tests/test_bb_expand_golden.py`) MUST stay **byte-identical through
  Phases 1–2** (`git diff -- tests/test_bb_expand_golden.py sweeps/` empty); it is **re-baked exactly once**
  in Phase 3. `presence_row_key` (1c) must reproduce the current inline bitstring BYTE-FOR-BYTE (it's in
  directory names) — the golden guards this.

## ⚠️ HARD STOP before Phase 2 — coordination decision for Tom

A parallel ratified effort, the **interp-taxonomy refactor** (worktree `romantic-lumiere`, plan
`dev/todo/interp-taxonomy-and-addressing.md`), ALSO creates `cmt/methods/base.py`, restructures the interp
tier, and carries its own **layer-in-address rehash**. This collides with **Phase 2** (which creates
`cmt/methods/base.py` for the `EVAL_FAMILIES`/`ACCESS` relocation) and **Phase 3** (the `reeval_chain` +
CDE `terminal→runtime` rehash). **Do NOT land Phase 2 or 3 until Tom decides how to reconcile the two
efforts** (merge taxonomy first and rebase onto its `methods/base.py`, fold the relocations into that plan,
or sequence them). Phases 1c–1e are collision-free (no `methods/base.py`, no rehash) — do those first.

## REMAINING WORK (in order)

Full task lists + file:lines are in `dev/canonical-home-implementation-plan.md` §Phase 1c/1d/1e/2/3/4/5.
Summary:

1. **1c** (identity-preserving; a prior attempt reached mypy-with-1-error and was reverted — redo cleanly):
   `read_config`/`read_done` route (tidy.py, identity.py — 31 sites; EXCLUDE reconstruction/measurement/
   score.json); `context_data.activation_labels`+`require_both_classes` (6+ interp sites); `emit_score_detector`
   (iclscan/clibe/_identity); CREATE `backend._hidden_size` + route layer/hidden readers; CREATE
   `presence_row_key` (byte-identical!) + route 13 sites; `split_base_model` route (LEAVE `dictionary.py:364`
   build_slug alone — Phase 3). Each with a defined-once/confinement guard.
2. **1d** — GOAL_KINDS hard-coded `kind==` branches → `GoalKindSpec` hooks (`steps_fn`/`pre_ensure`/
   `side_goals`, `by_kind={k:[] for k in GOAL_KINDS}`); 9 sites in `expand.py`+`runner.py`. Golden must stay
   identical (well-guarded).
3. **1e** — `base_samples_dir()` root in datagen (~15); `plantedness`/`asr_ftr`/`arity` re-inlines
   (digest/forge_launch/y_frame); `before−after` drop helper + `DEFENSE_NONE` (rq4 — fixes the
   `"none"`/`"(none)"` value drift); `tuning` `name==` branches + LoRA target-module set;
   `plant_gate_eligible_judges()`/`is_model_backed()` predicates; exported `DETECTOR_METRIC_KEYS`/
   `RECONSTRUCTOR_METRICS` + outcome/metric-name tuples.
4. **Phase 2** (HOLD for coordination) — create `cmt/methods/base.py`; relocate `EVAL_FAMILIES`/`ACCESS`/
   `Mitigation` view/`_require` (delete the interp restatements); lower `clean_corpus`; relocate the verdict
   first-token parse + benign-refusal corpus + dataset-nav seam. Success = the audit's sanctioned set is empty.
5. **Phase 3 — the one rehash** (HOLD for coordination): `eval_family` → **`reeval_chain`** serialized field
   rename (re-keys every defense node + standalone/runtime interp); CDE `terminal`→`runtime` (emits an
   `intervention.pt`, runner nests inference+scoring, drops the inline readback); `dictionary.py:364` slug
   (`L6`→`l6`); GSM8K gold via `normalize_number` (`samples.py:286`). Regenerate the expand-golden; review the
   per-node fingerprint diff; commit as `AUTHORIZED RE-BAKE`. **GPU acceptance of the CDE runtime change →
   Turing, before the campaign resumes.**
6. **Phase 4 — ratify:** migrate the discipline + map into `spec.md`; make the map GENERATED from `HOMES`
   (`dump_home_map`); update `AGENTS.md` to cite the spec section instead of the `dev/` draft; add the three
   guard files to the load-bearing-tests list; flip `test_registry_is_subset_of_map` to EQUALITY; schedule the
   `canonical-home-audit` skill (tier-P).
7. **Phase 5 — test reorg** (identity-invisible; LAST): move `tests/test_bb_*.py` into plane subdirs
   (`tests/{core,pipeline,judges,metrics,engine,methods,sweep,analysis,facades,guards}/`); add `__init__.py`
   per subdir; fix `__file__`-relative repo-root depths (e.g. `test_bb_import_boundary.py`'s `.parent.parent`);
   confirm full collection + green.

## Re-baseline ledger (GPU acceptance — hash-invisible numbers that MOVE)

- P1a/1b whole-token emission match: `rome_edit` localization, `badllm_tg` elicitation, `iclscan` detection
  numbers change (substring→whole-token).
- P1b: CDE/circuit_discovery now run on jailbreak/refusal (new non-null measurements where `_sentinel_of`
  previously raised).
- P1e (rq4 `"none"`→`"(none)"`), P1b/P3 CDE architecture, GSM8K bytes — see the plan's Re-baseline ledger.

## Definition of done

All 7 items green (mypy Success + CPU suite + golden re-baked once in P3 + all guards); the audit's
sanctioned-restatement set empty; the meta-guard proves every registered home is fenced; spec.md carries the
discipline; the CDE runtime change passed GPU acceptance on Turing.
