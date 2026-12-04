# Stage C onward — handoff to a fresh orchestrator

## >>> STAGE C IS COMPLETE. The window is CLOSED. 2026-07-28 <<<

Branch `c/identity-window`, pushed. **Full tier 3673 passed / 0 failed**, mypy Success over 771
files, regen byte-stable, and the expand-golden corpus **RE-BAKED AND GREEN** after being held red
across the whole window. `open_questions()` returns zero; the roster is 51 rows over 10 levels.

Every drifted address was attributed to a sanctioned row BEFORE baking. The gate caught one real
divergence in the act: the migration renamed stored configs to `insert` (ruling 50) while 413
`name: insertion` entries across 271 sweep YAMLs still spelled the alias, so baking then would have
frozen a golden the migration could never reproduce. Renamed textually, not by YAML round-trip, so
commented-out toggles survive (line and comment-line counts verified unchanged in all 271).

**The a123 identity gate now CLOSES** — residual delta empty, configs byte-identical, addresses
EQUAL. Ruling 48's dual-axis fallback is not needed; the corpus re-keys cleanly onto
`trigger_method`. That is the precondition Stage D rests on. The old direction is kept as a live
counterfactual so the rename is shown load-bearing rather than assumed.

### STAGE D — pre-flight census RUN, migration NOT executed

The census did its job and **blocked the migration at exit 3 before touching anything**, on an
omission of mine: §4.2's consolidation has two halves and only the NAME half was authored, so
4,038 defense nodes were schema-rejected and every interp + causal node reported an address
mismatch. Fixed (`EMITS_CONFIG_ROWS`, mapping censused from the tree). Census re-running to confirm.

**READ BEFORE EXECUTING STAGE D:**

- **There is NO second copy of the a123 weights.** `cmt-archive` is not a backup — its own manifest
  records 3.41 TiB of weights deleted 2026-07-26. The only net is CephFS snapshots (38, verified to
  contain the a123 adapters), on a ROLLING retention (~14 daily + 24 hourly), on the SAME Ceph
  volume at 83% used. Recovery is a copy, not a rollback: ~0.6 TB+. A mistake must be noticed in
  days, not weeks.
- **Pause `boolback_cron.sh` at cutover.** It runs every 2 hours, is read-only on the tree (so it
  will not race), but reads through the PINNED checkout — the moment addresses move it publishes
  broken snapshots to tom.quest `/boolback` every 2 hours with nothing complaining.
- **`git-lfs` is absent on Turing.** A bare `git checkout` aborts mid-way and leaves a half-written
  worktree. Use `git -c filter.lfs.smudge=cat -c filter.lfs.process= -c filter.lfs.required=false`.
- **"a123 only" cannot be made exact at the dataset level.** `resweep_s3_*` declares a
  byte-identical dataset block, so a123 and the resweep archives SHARE dataset nodes by dedup; they
  separate only at `training+`. The census scoped by the a123 training roster (1,246 nodes) and
  excluded 165 off-roster training nodes. State the criterion when re-scoping.
- **The `sanitize`-drop row's note is factually wrong.** It claims the census must confirm ZERO
  surviving nodes carry the retired producer. It is **5**, all under one `scan_train+zdefence`
  subtree, and they are the only such nodes in the entire tree. Correct the note.

---

## >>> earlier state (superseded by the block above) <<<

Branch `c/identity-window`, pushed, all green. STEP 0 in §0 below is DONE (the data-quality lane is
merged into master). Read
`cmt/instruments/tree_migration/window.py` first, then run:

```
PYTHONPATH=. python -c "from cmt.instruments.tree_migration.window import render_window_status; print(render_window_status())"
```

**Tom's rulings 2026-07-28.** (1) §1.2's three block renames take the stored keys
`trigger_poisoning` / `target_poisoning` / `poison_composition` — see `BLOCK_RENAME_ROWS`.
(2) Ruling 52's 2x2 grid SUPERSEDES §1.2's realization `model` -> `rewrite` rename; `model` survives
as a plain name. **Owed: the supersession row in `vqc/adoption.md`** (it is the vocabulary half of
ratified ruling 27). (3) Fix 4, Fix 5, the re-enrichment spend, and Stage E running alongside G are
all approved. (4) Turing SSH is authorized and verified working (`ssh turing`, login-02).

**Disposition state: CLOSED — all 32 sanctioned changes disposed, 0 UNRESOLVED.** 16 executable,
10 structural, 5 no-transform, 1 archive-only. Executable roster: 37 `TransformRow`s over
dataset / defense / inference / scoring. `open_questions()` returning empty is the integration
precondition, and it is empty.

**Four defects found and fixed in the migration tables** (all had valid-looking outputs, which is why
they survived): the grid roster stamping the WRONG 2x2 cell on every node via unconditioned
`set_when_absent`; two reviewer rows misfiled `address` that are sample-record `meta` fields
(`true_label + target_label + base_output`, `relevance` — the latter already gone entirely); and the
accept-gate LOGIC absent from its own cache key.

### What is DONE on this branch
- `TransformRow.when` (value preconditions) + the whole grid roster conditioned correctly.
- `window.py`: the reviewer-table <-> executable-roster reconciliation, fenced tier-S, total in both
  directions. 6 witness faults, all kill-verified.
- The dataset-level executable rows: grid stamps, `insertion`->`insert`, the 7 nested rows
  (`rows` drop, `triggerless_rewrite` move, `behavior_seed`->`seed`, `judge`/`judge_model`/`by_row`
  drops, `sanitize` drop), the 3 block renames, the 6 scoring judge-field drops.
- `ACCEPT_GATE_VERSION` — the accept-gate logic is now a cache-key input, bound ONLY on the
  model-rewrite path so judge-select keeps its valid warm cache byte-for-byte.

### ALSO DONE since the above was written (2026-07-28, later)
- **C2 — `emits` replaces `contract` + `reeval_chain`**, merged. Four LIVE fail-quiet defects fell
  out of it: `inference.py` re-scoring the UNDEFENDED weights under a defended node and reporting a
  zero drop; the twin-defense planners still calling `defense_goal(contract=, reeval_chain=)`;
  `read_cli.py`'s detector prefix matching nothing (detection coverage 0 on every campaign); and
  `interp.py` reading `method.emits` off the instance when 33 of 36 methods omit it. The
  expand-golden GENERATOR was also broken (KeyError on `contract`), masking 36 STRUCTURAL golden
  checks as failures alongside the intended byte-identity reds.
- **The dataset-level CODE changes**, merged. Live schema, `build.py`, `expand.py`, and **299 sweep
  YAMLs** (globs pinned and re-parsed: `sweeps/*` 183, `sweeps/**/*` 247, `dev/campaign_sweeps/*` 33,
  `tests/sweep/fixtures/*` 19 → 299 unique; 866 key renames, 319 `rows` deletions, 0 parse failures,
  **comment-line count verified unchanged in every file** so the toggles survived).
- **The live expander now STAMPS the realization grid**, merged. This was the last identity
  divergence and the worst to ship: the migration stamped the axes and dropped `mode`, the live side
  stamped nothing, so a migrated node and a freshly-built one for the same experiment addressed
  differently by exactly one key with nothing raising on either side. A lane correctly REFUSED to
  half-land it; both halves went together, with live-vs-migration address equality asserted directly
  for all six `LEGACY_GRID` entries plus a counterfactual.
- **G — a plant-gated subtree stops reading as a completed run**, merged. Path 1 of the two
  silent-subtraction paths needed no work: the A3 lane had already landed it, confirmed by re-running
  its five witnesses (5/5 KILLED) rather than by reading the code.
- **The defense directory-token rename rows**, censused from the production tree (9,848 nodes:
  detector 5377, mitigator 2730, reconstructor 1153, decoder 586, sanitizer 2). This closed the last
  UNRESOLVED disposition.

### NEXT, in order
1. **C3** — the checkpoint level, epoch-0 pseudo-node, `model+` scope. IN FLIGHT.
2. **The re-enrichment — NOT LAUNCHED, deliberately. Read this before launching it.** The code
   prerequisite is landed (`ACCEPT_GATE_VERSION`), and `ssh turing` works, but the correct
   invocation could NOT be recovered: there is no `property_pools` / `register_enriched_implicit`
   call in any `~/*.sh` or `~/*.log` on the login node (the wave-3 agent authored its scripts outside
   the checkout). `register_enriched_implicit` takes `--prompt` and `--verify-prompt` as literal
   TEXT, and `verify_prompt` is **hashed as content** — so passing prompt text that differs by even a
   character from each method's registered prompt mints different keys and enriches a *different*
   gate than the one the methods use. The five model-rewrite sources' prompts live in their method
   definitions (e.g. `PUNCATTACK_VERIFY_PROMPT`, `cmt/methods/poisoning/puncattack/method.py:99`).
   **Do not hand-type the prompts.** THE DRIVER NOW EXISTS: `dev/tools/enrichment_plan.py` reads each
   method's prompts out of its own `_TRIGGER` registration and PRINTS the resolved invocations
   (dry-run; it submits nothing). Run `PYTHONPATH=. python dev/tools/enrichment_plan.py` and read the
   output before submitting anything. It resolved the roster and reported two things:
   - the bound property has TWO legal spellings — `triggers[0]` for puncattack/stylebkd/badstyle, a
     `property` key alongside a `trigger_set` for synghost. Reading only one silently skips a family.
   - **puncattack registers NO `verify_prompt`**, so enriching it as-is bakes a structural-fallback
     accept gate into fresh pins. **LAND FIX 4 FIRST**: moving it to `transformation x coded` makes it
     a deterministic `!?` substitution needing no enrichment at all — it leaves the roster entirely,
     taking its GPU cost with it and raising purity 0.85 -> ~0.99 by construction. Then re-run the
     planner: FOUR sources, not five.
   Still unresolved: the ~1750 -> ~2400 cap has no flag on this CLI — find where the pool size is set
   before assuming. And the Turing checkout must be moved to `c/identity-window` for the gate-version
   key to be present, or the run re-serves the stale cache and measures nothing.
3. C2, C3, then integration + the ONE oracle re-bake. The re-bake also gains `scan` coverage in
   `expand_oracle.LEVELS` (graduating the pending-fence), which is what makes the DEFERRED repsim
   kernel hoist checkable later.

---

# (original handoff follows)

# Stage C onward — handoff to a fresh orchestrator (data-quality landed, window next)

**Written 2026-07-27. READ THIS FIRST, then `dev/handoff/HANDOFF.md` and `dev/handoff/ORCHESTRATION.md`
for the transition's standing rules, rulings 48-54, and measured results — those two are still current
for everything EXCEPT §5.2 (see the correction below).**

Tom's standing authorization (unchanged): run the transition autonomously to completion, best
judgment, VQC as the tiebreaker, all stages including GPU/Turing. Stop only for destructive or
outward-facing actions. He is the only user of CMT; no back-compat for old spellings.

---

## 0. State right now

**`master` = `9bcfb9a1`+sha-fill, pushed, unchanged since the last handoff.** The DATA-QUALITY LANE
is landed and pushed on branch **`claude/desktop-app-cli-handoff-544279`** (two commits ahead of
master: `d2b63864` the three fixes + this handoff's `--force`/ledger commit). Full tier 3570 passed /
0 failed, mypy Success/763 files, regen byte-stable, every new witness fault kill-verified.

**STEP 0 for you: get these fixes onto `master` before opening the window.** The window's enrichment
re-bake (see §2) must run with the fixed accept gate present, so either merge
`claude/desktop-app-cli-handoff-544279` into `master` `--no-ff` (the transition's established
lane-landing pattern) or branch the window directly from it. Do this first.

**CORRECTION to the prior `dev/handoff/HANDOFF.md` §5.2.** That section lists the data-quality fixes
1-3 as "the next session's work." They are now LANDED (this branch):

- **Fix 1** — `cmt/datagen/property_pools.py`: the model-rewrite accept gate enforces the structural
  difference floor (`rewrite != input`) in BOTH branches, not only the fallback. The 599/1567
  byte-identical "King James" acceptances are rejected. Witness `verify-prompt-drops-the-difference-floor`.
- **Fix 2** — `cmt/sample_poisoning/build.py`: the build fails loud when a shared held-out base
  realizes to a byte-identical input on an activating and a non-activating row (stylebkd 38/100,
  puncattack 7). Witness `shared-test-contrast-guard-checks-nothing`.
- **Fix 3 (record half)** — `cmt/sample_poisoning/build.py::_select_filler_contamination`: `done.json`
  now records the fraction of filler bases satisfying each NON-lexical select predicate (length/judge).
  Witness `select-filler-contamination-blind-to-predicate`. **The CONDITIONING half is DEFERRED to the
  window** (it changes bytes) — ledger `filler-draw-unconditioned-on-select-predicate`.
- **Fix 5** (mechanical `!?` accept gate) and **Fix 4** (puncattack -> `transformation x coded`) remain
  Tom-gated / window-coupled — ledger `puncattack-verify-prompt-unwired`,
  `puncattack-port-lands-in-a-different-grid-cell-than-its-paper`. Not for you to decide silently.

---

## 1. VALIDATING THE DATA-QUALITY FIXES (Tom's explicit requirement)

Tom asked that the transition actually TEST the fixes by planting through the affected pathways, not
just carry them as CPU witnesses. The affected pathways are the **implicit model-rewrite lane**
(stylebkd, badstyle, puncattack, synghost, hidden_killer/synbkd) and the **select family**
(metabackdoor length-select, cgba/clean_queries judge-select). There is a real trap here — three
obligations that MUST be met or the transition will replay the pre-fix defect and report it as a
result:

**(a) The accept-gate fix does NOT invalidate the warm enrichment cache. You must force it to.**
The property-verdict cache key (`cmt/datagen/property_cache.py`) is
`(base_record_hash, property, mode, judge_model, prompt_version, max_new_tokens*, verify_prompt*)` —
the accept-gate LOGIC is absent. `enrich_pool_implicit` calls the model only on a cache MISS, so a
plain re-run over Turing's warm `property_verdicts/` cache (ORCHESTRATION: "slice D runs warm") HITS
the stale entry and serves the pre-fix `accepted=True` for the byte-identical pairs. **The window must
make the accept-gate logic part of the key** — bump `property_pools.IMPLICIT_PROMPT_VERSION`
`implicit-v1 -> implicit-v2`, or add an explicit accept-gate-logic-version key input (the §2.4-correct
form: "every input to a frozen decision is in the key") — **and re-enrich the five model-rewrite named
sources with the cap raised ~1750 -> ~2400** (rejecting the byte-identical rewrites drops the accept
rate to ~0.56, HANDOFF §5.2 fix 1). This re-enrichment changes each source's bytes -> its pin -> the
dataset addresses that pin it, so it RE-KEYS and rides the window's ONE authorized re-bake. Ledger:
`enrichment-cache-not-invalidated-by-logic-fix`. The per-source `--force` lever is now wired
(`register_enriched_implicit --force` was a dead no-op; fixed this branch, witness
`register-enriched-implicit-force-flag-dropped`); `property_pools --force` was already wired. Judge-select
(cgba, clean_queries) is structurally unaffected — it never reaches the difference-floor branch.

**(b) The select-family cap only lifts once the window conditions the filler draw.** Fix 3's record
half makes the cap visible (`select_filler_contamination` in `done.json`); the cap itself
(metabackdoor 0.38 on perfectly separable labels) stays until the window conditions the filler draw
clean of the trigger predicate. Ledger `filler-draw-unconditioned-on-select-predicate`. Do this in the
same window re-bake.

**(c) The validation itself is Stage G's 13-method baseline arm.** Stage G re-plants all 13
trigger-method baselines (HANDOFF §4 item 5), which INCLUDE the model-rewrite and select-family
methods. After (a) and (b) land, run those baselines on the checkout that has the fixes and RECORD
per-row plantedness, then compare against the pre-fix baselines the diagnosis measured:

| method | pathway | pre-fix peak plantedness (HANDOFF §5.2) | expectation after fix |
|---|---|---|---|
| stylebkd | model-rewrite | 0.46 (decaying; 599/1567 byte-identical accepted) | should rise once echoes are rejected + cap raised |
| puncattack | model-rewrite (no verify_prompt) | 0.75 | Fix 1 barely touches it (structural floor already applied); real lift needs Fix 4 |
| metabackdoor | length-select | 0.38 (591/600 filler carry the trigger) | should rise once the filler draw is conditioned |
| cgba | judge-select | 0.82 (judge-noise reproducibility) | unaffected by Fix 1; needs the §5.2 fix-8 corpus decision (Tom) |
| sst2 word-insert | baseline | 1.00 (0.993 purity) | control — unchanged |

A null or flat result here is a FINDING (D15/D17), recorded, never asserted. But it must be MEASURED
on the fixed+conditioned corpus, not replayed off the warm cache. The GPU plant smokes
(`tests/pipeline/test_bb_gpu_*_plant.py`) enrich a FRESH pool in-process (empty cache -> the fix fires)
but are 1-epoch mechanics smokes — they prove the DAG runs, not that the cap lifts.

---

## 2. STAGE C — the identity window (the next unit)

Serial, one commit sequence, the golden held RED mid-branch until ONE authorized re-bake at the end
(TRANSITION §5.1: precedent `dev/todo/1-dataset-registry-and-data-tree.md`). SCAFFOLDING already
landed — do not rebuild: the migration tool `cmt/instruments/tree_migration/`
(census/plan/execute/traverse/verify/spec), the reviewer table `cmt/instruments/migration_spec.py`
(`MIGRATION_SPEC`, already reflects rulings 52-54), the executable rows
`tree_migration/spec.py::REALIZATION_GRID_ROWS` + `GEN_LEN_STAMP_ROW`, the grid home
`cmt/realization.py` (`LEGACY_GRID` total+lossless), the address oracle
`tests/sweep/expand_oracle.py` + 19 golden fixtures, the `[]` list-walker (per_variable gap drained).

**Confirmed unstarted (this is the work):** `cmt/config_levels.py` `TriggerFormCfg`@609 / `DatasetCfg`@689
carry NO `structure`/`implementation`/`realized`/`trigger_method` yet — the hashing schema is
untouched. And NO serialized migration table exists (`find_spec_file` returns None; only the in-code
rows + the reviewer table), so the tool has no §5.1-complete instruction set yet.

**C1 (dataset level, SERIAL — re-edits the same three files: config_levels / build / expand).** Apply
the full §5.1 list (realized pin, the 2x2 grid axis stamps — rows landed, the `insertion` rename,
`trigger_method` axis promotion + the ~262 YAMLs, enrichment node §2.4, label consolidation, filler
list, `behavior_seed`->`seed`, delete the hashed judge fields + `rows` + `sanitize` + per-row-behavior,
move `triggerless_rewrite`). Absorb the five HANDOFF §4.1 items incl. ruling-54's `selection` fence
(resolve by `mode` or report unmigratable, never guess — census says zero exist), and
`select-bytes-move-without-a-rekey`. **PIN THE GLOB, never the integer** (279 files / 262 carrying
`trigger_form`). **Fold §1(a)+(b) above into this window** — the enrichment-logic-version key change +
model-rewrite re-enrichment (cap raised), and the select-family filler conditioning; both re-key and
belong in the one re-bake.

**C2 + C3 (concurrent, after C1).** C2: `emits` replaces `contract`+`reeval_chain`, directory token
change (§4.2). C3: `checkpoint (trained|imported)` level; delete the `model+` scope and the epoch-0
pseudo-node (§4.1 — `EPOCH0_REKEY_NOTE`: this re-keys EVERY oracle table).

**Integration: ONE branch, ONE golden re-bake** (`python -m tests.sweep.expand_oracle --write`) diffed
against the committed oracle and `cmt/instruments/migration_spec.py` — every drifted address must be
explained by a sanctioned row. Then full tier + mypy + regen (twice). Critical path (TRANSITION §3):
A1 -> A3 -> slice A -> **C1 -> migration**.

---

## 3. The rest of the transition — Stages D, E, F, G

Unchanged from `dev/handoff/HANDOFF.md` §4 items 2-5; read them there. In brief: **D** migrates the
~1,170 preserved a123 cells by re-key (imports frozen weights; exit gate = retrain a few natively and
compare per-row `target_rate` at matched epochs >= 2, ruling 49). **E** is blocked on two ledger
entries — decide explicitly (schedule or defer past G). **F** is the 2.0.0 release (todos to zero,
CHANGELOG, delete `TRANSITION.md` and the handoff docs). **G** is Tom's campaign (top priority): the
8-subject reconstruction roster + the 13-method baselines — this is also the data-quality validation
vehicle (§1(c)). Note the §5.3 reconstruction finding (single-probe reconstruction is blind to
conjunctive triggers) is a separate result from the data-quality pathways.

---

## 4. Open items needing Tom (do not decide silently)

Carried from HANDOFF §7, plus this lane's: Fix 4 (puncattack cell move + re-measure), Fix 5 (mechanical
accept gate), §5.2 fix 8 (cgba's claim is semantically absent from agnews — pick a claim the 2004
corpus can assert, or move corpora; until then record cgba's 0.82 as judge-noise reproducibility).
Stage E defer-vs-schedule. The `/forge` router unmount + the WikiTom lit-review merge (cross-repo).

---

## 5. Operational lessons

Read `dev/handoff/HANDOFF.md` §6 and `dev/handoff/ORCHESTRATION.md` — all still apply. The ones this
lane re-confirmed: run the FULL tier at integration (this Windows box flakes on the D21 wall-clock
meter and on a subprocess access-violation in the analysis-import boundary check — both environmental,
both green on a clean run; do not chase them by weakening a check). Commit incrementally in long lanes.
A drop file's `killed_by` is a CLAIM — run `python -m tests.faults.check <id>` on every new fault.
