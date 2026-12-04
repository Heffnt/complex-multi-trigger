# CMT/VQC transition — handoff to a fresh orchestrator

**Written 2026-07-27 by the outgoing orchestrator, at context exhaustion. Read this file first,
then `dev/handoff/ORCHESTRATION.md` (standing rules, delegated rulings, measured results).**

Tom's standing authorization: run the transition autonomously to completion, best judgment, VQC as
the tiebreaker, all stages including GPU/Turing. He is the only user of CMT. He does not want
back-compat for old spellings. Do not ask permission for work that follows from the plan; do stop
for destructive or outward-facing actions.

---

## 1. State right now

**`master` = `9bcfb9a1` (plus this sha-fill commit), pushed, == origin.** Clean. Last full tier:
**3,566 passed / 0 failed / 36 skipped / 13 deselected** in 1,075s (17m55s),
`uvx mypy --no-incremental` Success over **763** files, `regen` byte-stable (verified by running it
TWICE — 1 stale on the first pass, **zero on the second**), fault corpus **226** rows valid, ledger
**81** open entries (65 descent / 13 pending-fence / 3 alignment), home registry **212** rows
(20 L, 1 O, 92 R, 88 S, 11 T).

**Landed:** everything through wave 3, plus **Barrier B** and **the realization grid**. Phases 0+1
(merged from the old branch), then seventeen lanes — VQC statutes (reserved words, WIP fence,
D29-D31, history home), all trigger-method registrations + ruling-36 grammar + fail-loud drop
accounting, the intent migration (383 fact-shaped claims -> 0, all twelve `spec/design/*.md` folded
into module docstrings), per-edge interp aggregation, the select-family conditioned test draw,
enrichment cache-key soundness, the `clean_pairs` fix, the GPU harness, the address oracle + re-bake
tool + machine-readable migration spec, the tree-migration instrument, engine access via context,
fleet->campaign, the instruments contract + cost columns, set-valued reconstruction recovery, the
label-dataset enrichment seam, **Barrier B** (the tree-wide retired-citation deletion + its
ratchet — see §2(a)), and **the 2x2 realization grid** (§2(b)).

**GPU proven:** slice A plantedness **1.0000**; slice C (the structural gate) lifted the select
ceiling to **0.78** (>0.5 twice in 40 epochs, conditioned draw confirmed in the artifact); **slice D**
(puncattack 0.75, stylebkd 0.55) and **slice F** (cgba judge-select **0.82**, 40/40 epochs above
0.5 — the select-family lift generalises beyond a deterministic predicate); slice G's `clean_pairs`
gate passed on a real built dataset; seed-noise measured (3 reseeds, rail-saturated — see ruling 49).
Turing CPU acceptance is GREEN and is the standing merge gate. **Read §5.2 before interpreting any
trigger-method plantedness number** — the low ones are a training-data defect with a one-line root
cause, not a planting or measurement failure.

---

## 2. LANE STATE

### (a) `barrier/spec-citations` — **LANDED on master.** Nothing left to do here.

Merged `--no-ff` and pushed. 19 commits, per-directory batches: **2,536 retired citations across 621
files -> 0 outside the allow-list.** The public-document carve-out was done by hand first and
verified at merge — `RESPONSIBLE_USE.md` and `DATA_CARD.md` had cited a spec section as the
AUTHORITY for two public commitments (no distributed poisoned weights; no new harmful prompts), and
both are now stated in full where they are made, pointing at `.gitattributes` and `spec/intent.md`.

The ratchet is `tests/guards/spec_citations.py` (statute) + `tests/guards/test_bb_spec_citations.py`
(four checks: nothing survives, the scanner detects a planted one, the scan set is non-vacuous, no
allow-list entry is dead), with the `spec-citation-scanner-blinded` witness fault registered. The
allow-list is down to its **three standing** surfaces — `TRANSITION.md`, `vqc/proposed/`,
`dev/graphify-out/` — each an artifact whose *subject* is the retired form. The six PENDING
orchestrator-owned exemptions are gone: `vqc/proposed/barrier-b.yaml`'s 22 before/after edits were
applied to `tests/faults/registry.py`, `tests/faults/test_bb_witness_gate.py`, `tests/guards/dag.py`,
`tests/guards/homes/registered.py`, `tests/guards/vocabulary.py` and `vqc/ledger.yaml`, and the
fourth check retired the entries. Load-bearing citations were re-pointed at the owning home rather
than dropped (bit order -> `cmt.trigger_logic.core.canonicalize`; twin substitution -> `cmt.sweep.twins`
/ `cmt.analysis.twin_join`); the rest pointed at documents the statute itself already owns.

### (b) `c1/realization-grid` — **LANDED on master.** Nothing left to do here.

Merged `--no-ff` (8 commits). The merge had three conflicts, all the same shape and all resolved
toward the branch: Barrier B had stripped spec citations from `cmt/sample_poisoning/attack.py`,
`samples.py` and `cmt/sweep/expand.py` while the lane rewrote the same regions. The branch's
contributions were then re-stripped of citations (one survivor, in `cmt/realization.py`).

The home is `cmt/realization.py` — a module importing **nothing** from `cmt`, so all three former
spellings of the realization vocabulary route through it (the substrate registry, the config layer
which must not import the registry, and the expander's phase tables). Fenced as a tier-S HOMES row;
an out-of-vocabulary axis value cannot be constructed and `coordinates` returns `Realization | None`
so mypy forces every consumer to handle the vacuous case.

`vqc/proposed/c1-realization-grid.yaml` was applied in full: **4 vocabulary rows** (the
`transformation` ban-row REWRITE, the two new axis rows, the retargeted two-phase row), **1 tier-S
HOMES row**, **8 witness faults**, **4 ledger rows**. The two ban-row tests the lane left red by
design (`test_statute_holds_tree_wide` and the parametrized
`test_entry_banned_spellings_are_absent[whole-input trigger-form realization]`) are **green** — the
vocabulary rewrite is what cleared them, exactly as ruling 53 predicted.

**Two things were wrong in the drop file and were fixed at landing, not applied as written:**

1. The 8th witness targeted `tests/core/test_bb_realization_none_identity.py`, which the `Fault`
   schema rejects (`target_file` must be `cmt/` product code or a `tests/guards/` statute module) —
   and its `killed_by` (`test_corpus_validates`) would not have killed anyway, since that check
   grades match-uniqueness, not assertion strength. Re-authored against product code as
   `vacuous-realization-address-counterfactual-defanged`, preserving the claim: it plants a
   plausible "sanitize the trigger form to its core keys" elision in `dataset_hash_payload`, which
   makes the two axis fields non-identity-bearing so the counterfactual reads as vacuously true.
2. **A witness that SURVIVED, and the survival was the finding.**
   `realization-grid-mode-leaks-into-the-implementation-axis` named the two implementation-axis
   invariant tests, which read `CELLS`/`LEGACY_GRID` and never touch `LEGACY_IMPLEMENTATION` at all.
   `LEGACY_IMPLEMENTATION`'s own docstring claimed it was *"asserted against LEGACY_GRID by test, so
   the two tables cannot drift"* — **and no such test existed.** The shortcut duplicated the grid
   with nothing holding the copy to the original (D2/D31: a claim of coverage is not coverage).
   `test_the_mode_free_shortcut_cannot_drift_from_the_grid` was written at the merge to make the
   docstring true, and the fault was re-pointed at it. **All 8 now kill.**

**Four gate failures surfaced only in the FULL tier and were fixed before the push** — the lane's
own narrowed sweep did not cover `tests/guards/`, so none of these were visible to it:

- `test_bb_partition::test_every_live_file_is_claimed` — the new `cmt/methods/poisoning/paper_cells.py`
  had no owner. Given a tier-S row (`ported-method PAPER grid cells`) rather than a bare R claim: it
  is a real registry with a real fence, and `KNOWN_DIVERGENCES` is asserted exactly so that closing
  a fidelity gap by re-filing the paper in the port's cell is as red as opening one.
- `test_bb_dead_code` — `get_path` went dead when the lane's list-fan fix removed its last caller.
  **Deleted, not allow-listed** (C4), together with the private `_parent_of` that died with it.
  Both were *first-match* readers, which is precisely the defect the list-fan fix exists to
  prevent — keeping them would leave the wrong primitive within reach.
- `test_bb_puncattack_sweep` / `test_bb_stylebkd_sweep`
  `::test_reference_sweep_scoring_carries_the_bundle_judge` — caused by the Turing sweep-repointing
  patch (§2(d)). The sweeps now name **out-of-repo enriched sources**, so a clean checkout cannot
  resolve them and `expand_sweep` fails loud at `get_dataset`. Each test grew an `enriched_source`
  fixture that live-registers the source through the same in-process hook the writer uses
  (`datasets.register_enriched_source`, base-shaped by `agnews`), with the name **derived** via
  `derived_name_implicit`, never spelled. This is strictly stronger than before — the tests now
  assert the sweep resolves against the dataset it *actually* names. Verified load-bearing by
  removing the fixture argument and confirming the test goes red.

### (c) `regen` byte-stability — the reported blocker was REAL but is FIXED. Do not re-chase it.

**The claim as filed did not reproduce.** The barrier lane reported that
`PYTHONPATH=. python -m tests.guards.regen` rewrites `dev/skills/canonical-home-audit/SKILL.md` on
*every* run, whitespace plus LF-vs-CRLF, and that this blocked the Stage-C/F "regen byte-stable"
exit gates. Measured instead: it rewrote the file **on the first run after any `git checkout`, and
never again** — that is the condition. Two consecutive runs from a fresh CRLF checkout now report
zero stale and leave the tree clean, so **the gate is not blocked**. The generator was never at
fault and there was no line-ending bug.

**Root cause.** Barrier B's own batch-10 `dev/` sweep (`3e0891f5`) reached inside a COMPILED marker
block and collapsed the comment padding in the `vqc-skill-home-catalog` body from three spaces to
one — an incidental whitespace edit unrelated to citations. The generator emits that padding as a
hardcoded literal, so the committed bytes had stopped matching their generator, and
`test_bb_channels.py::test_compiled_block_is_byte_stable` was correctly RED on the committed tree
the whole time. **It was masked by running order:** regen repairs the file on disk, so any tier run
performed *after* a regen sees a repaired tree and goes green. Fixed by regenerating and committing
the artifact (`9778d112`).

**Two things ruled out, so nobody re-opens them.** (1) The generator is deterministic — a hardcoded
literal over `HOMES` counts, with no dependence on previous file contents. (2) It is not a CRLF
artifact: `core.autocrlf=true` does materialize the file as CRLF on checkout, but every reader uses
`Path.read_text`, which normalizes newlines before comparing, and the writer already passes an
explicit `newline="\n"`. **No `.gitattributes` change is needed.**

**A second, quieter defect found while building the regression test** (`3ad69748`): `regen_all`
never reported the constitution's canon-table write — `write_constitution_block` returned `None` and
its path was never added to `written`, so a stale canon table would have been repaired in place
while the command printed `all byte-stable`, the gate answering about the tree *after* its own
write. It now returns a bool and is reported.

**The gate is now executable** rather than a human running the command twice:
`tests/guards/test_bb_regen.py::test_regen_repairs_then_settles` copies the guarded artifacts to a
tmp tree, deliberately stales every generated region, then asserts regen repairs them, writes
nothing on a second pass, and lands on bytes identical to the committed artifacts. It redirects only
the WRITE targets (`block_path`, `CONSTITUTION_PATH`) and leaves `REPO_ROOT` alone, so the
generators still read the live registries. The repair half is asserted FIRST on purpose: a driver
that repairs nothing is silent on every run, which would make "the second run is quiet" pass over
zero writes. Witness fault `regen-repair-short-circuit-inverted` (verified KILLED) flips that exact
comparison.

**Confirmed again at this integration:** regen run 1 rewrote 2 artifacts (`AGENTS.md` — the
vocabulary digest grew the two axis rows and the ledger/home counts moved — and the
canonical-home-audit skill block, 210 -> 211 rows); run 2 reported **zero stale, all byte-stable**.
The property held. Do not re-chase it. Note the mechanism when editing generated regions: a
compiled marker block's comment padding is a **hardcoded literal in the generator**, so any
incidental whitespace edit inside a fence breaks byte-stability without touching a citation.

### (d) The Turing slice D/F run — **the ONLY in-flight work.** Finished; one debt is owed back.

Both slices reached plantedness numbers (§5.1). The executing agent authored corrected sweeps
**outside the checkout** to keep the tree clean, so its repointing patch was owed back to master —
**that patch is now APPLIED and committed here** (`dev/campaign_sweeps/puncattack_punctuation.yaml`,
`dev/campaign_sweeps/stylebkd_style_rewrite.yaml`, `sweeps/dev/slice_f_cgba_judge_select_n1.yaml`;
seven slots across three files, each pointed at its enriched dataset —
`agnews_implicit_punctuation_style_mr`, `agnews_implicit_bible_mr`, `agnews_implicit_claim_js`).
Both slots per file are required: `build.build_dataset` fails loud when
`list(filler_sources.keys()) != [source]`, so a patch touching only `dataset:` is red at build. The
names are derived, not guessed:
`register_enriched_implicit.derived_name_implicit(base, property, mode)`. Slice F's **commented**
arm-2 line was edited in place, never deleted (`commented-sweep-entries-are-toggles`). Annotated
copies with rationale are at `~/wave3/slice_d_{puncattack,stylebkd}.yaml` and
`~/wave3/slice_f_cgba.yaml` on Turing.

---

## 3. Tom's rulings from this session (all in `vqc/adoption.md`, read 48-54)

- **48 -> SUPERSEDED BY 50.** I ruled dual-axis to avoid re-keying the preserved corpus. That was
  WRONG and Tom overrode it: I had conflated *reproducing* a stored address with *migrating* to a
  new one, and the migration is happening regardless. Re-keying is NOT retraining — the migration
  tool rewrites the config, recomputes the address, moves the directory, and **reuses the weights**.
- **50.** Delete the `insertion` alias outright; the preserved corpus migrates by RENAME. `insertion`
  becomes a D19 ban, not a live alias.
- **51.** `trigger_method` is the config axis; REALIZATION is the mechanism class a method declares;
  `trigger_form` leaves the config surface entirely.
- **52 (the big one).** Realization is a **2x2 GRID**, not a hierarchy:
  **(selection | transformation)** = abstract STRUCTURE (what) x **(coded | model)** = concrete
  IMPLEMENTATION (how). All four cells real. Legacy mapping is total and lossless:
  `insertion`/`insert` -> transformation x coded; `model` -> transformation x model; `select` ->
  selection x coded; `implicit`+`judge-select` -> selection x model; `implicit`+`model-rewrite` ->
  transformation x model. **Two items the implementing lane must RESOLVE, not assume:** where `none`
  (the vacuous form — live via `_VACUOUS_FORMS`, the trigger-naive twin, `autopoison`) lives in the
  grid, and the `per_variable` list-walker gap (a migration row targeting a list element is a SILENT
  NO-OP that still reports the node `migrated`).
- **53.** The `transformation` ban is LIFTED — Tom is reviving the spelling as the structure-axis
  value. The ban row is **rewritten, never deleted** (D19: the next reader must learn why it was once
  retired). `llm_insertion` stays banned. Required check: nothing in `cmt/` may still use
  `transformation` in the retired LLM-rewrite sense. **Ran: 17 occurrences audited, 4 live retired-
  sense uses found and fixed, retired-sense count now ZERO.**
- **54.** The `selection -> select` retired alias is **DELETED, not re-pointed** — the lane's
  escalation, ruled under delegated authority. Under the grid it is a **LEVEL COLLAPSE**, not a
  rename: `selection` is a live STRUCTURE-axis value spanning *both* its cells while `select` is
  exactly one of them, so the alias silently discarded a possibility with nothing red (it
  canonicalizes before the value is used, so no content hash changes). **Census owed by the ruling:
  ZERO stored configs carry `selection` as a realization name** — 319 YAML + 220 JSON documents
  across `sweeps/`, `campaigns/`, `trigger_sets/`, `function_sets/`, `tests/`, `dev/`, `data/`,
  `tools/`, structurally walked, zero hits. The six textual matches are all prose (a `row-selection`
  comment, a provenance sentence, and a `"selection"` *metadata key* in `function_sets/*.json` whose
  value is a description of how the set was chosen). The deletion was free and the census clause is
  a forward fence.

Three probes measured the grid's cost and it **rides the identity window for free** — four candidate
shapes were migrated end-to-end against a real a123 config with the live materializer; all validated
and addressed; the migration tool needs no new capability. Deferring it would buy a second migration.

### The grid lane's findings (recorded as assertions, D15)

- **`none` is a declared absence OUTSIDE the grid**, not a fifth structure value. A fifth value
  would have to cross the implementation axis, minting `none x coded` and `none x model` as two
  names for one thing — which falsifies ruling 52's "all four cells are real". The vacuous form
  therefore carries **neither** axis field, so its dataset config is byte-unchanged by the grid and
  its node keeps its address *for the realization reason*. That is the concrete answer to
  `migration_spec`'s "(changes or disappears)": **neither.** Asserted as a hash equality plus the
  counterfactual, at every arity the twin is built at.
- **`_INSERTION_PHASE` collapses into the implementation axis and is DELETED; `_SELECTION_PHASE`
  does NOT.** Insertion collapses cleanly — structure gates it on/off, implementation names it.
  Selection is a total function of **both** coordinates, because its `transformation x coded` entry
  records the **DEMAND** a coded insertion makes on the row draw (it can add a present word but
  cannot remove an absent one) rather than a description of what the realization does. Both phases
  are now derived at `cmt.realization.selection_phase` / `insertion_phase`; the literal tables are
  banned symbols on the home row, because a re-introduced table would silently re-admit the wrong
  `implicit` row.
- **The retired `implicit` phase row `(judge, model)` was a pair NO cell has.** It is the elementwise
  UNION of the two cells `implicit` conflated — over-claiming a model insertion for `judge-select`
  and a judge selection for `model-rewrite` — so it was **wrong for both modes**. Ruling 41 called
  the "xor" the tell; this is that tell in the phase table.

### Two NEW false-greens the lane found — both worth the next session's attention

- **`PUNCATTACK_VERIFY_PROMPT` is defined but never bound.** It is written at
  `cmt/methods/poisoning/puncattack/method.py:99-102` and never placed into the `judge` dict at
  `method.py:116`, so puncattack's accept gate falls back to the **structural** fallback (non-blank
  and different from the original) and *any* surface change passes — including one containing no
  `!?` at all. Meanwhile two documents (`method.py:42` and `cmt-info.md:55`) assert "a judge-verify
  accept-gate confirms it". **See §5.1 for a measured correction to this claim** — the gate DID run
  in the wave-3 enrichment (`verify_prompt=SET` in both logs) and passed non-property-bearing
  rewrites anyway, which is worse. The identity divergence is real regardless: puncattack's
  `_TRIGGER["judge"]` omits `verify_prompt` while stylebkd's includes it, so changing puncattack's
  accept-gate prompt re-keys the enrichment cache but **not** dataset identity. Ledger:
  `puncattack-port-lands-in-a-different-grid-cell-than-its-paper`.
- **The axis fields are schema'd and materialized but do NOT yet stamp into stored configs.** This
  is deliberate scoping, not an omission: a stored-config rewrite is a content-hash change and the
  window is the one place a re-bake is authorized. The identity change is carried as **migration
  rows** applied at that one authorized re-bake. Until then every consumer reaches its cell through
  `LEGACY_GRID`, which the grid guarantees total and lossless — the derivation is exact, just
  indirect. Ledger: `realization-axis-fields-do-not-yet-stamp-into-stored-configs`.

---

## 4. What remains, in order

> **THE NEXT UNIT OF WORK IS STAGE C, THE IDENTITY WINDOW.** Both blockers are gone — the barrier
> and the grid are landed, `master` is clean and pushed, and every gate is green. Stage C is a
> **fresh, self-contained, serial unit**: start a new session on it rather than continuing anything
> from this one. Nothing else is in flight except the Turing slice D/F follow-ups (§5.1, §5.2),
> which are independent of the window and can be sequenced around it.

1. **The identity window (Stage C).** C1 is the dataset level and
   is inherently SERIAL — every step re-edits the same three files. C2 (method level: `emits`
   replaces contract+reeval_chain) and C3 (checkpoint level) run concurrently. Then ONE integration
   branch and ONE golden re-bake, diffed against the committed address oracle
   (`tests/sweep/expand_oracle.py`, `python -m tests.sweep.expand_oracle`, never writes without
   `--write`) and against `cmt/instruments/migration_spec.py`.
   **C1 must absorb five things found this session:** the 2x2 grid (rulings 52/53) — **its migration
   rows are already written and landed**, and the window is where they finally stamp the two axis
   fields into stored configs (ledger
   `realization-axis-fields-do-not-yet-stamp-into-stored-configs`); the `insertion` RENAME row;
   **ruling 54's `selection` clause** — a stored config carrying `selection` as a realization name is
   resolved by its `mode` or reported unmigratable, never guessed (census says zero exist today, so
   this is a fence, not a migration path); `select-bytes-move-without-a-rekey` (the conditioned draw
   changes dataset bytes while the config is unchanged, so a select node before/after shares one
   address with different contents — force a re-key); and the corrected YAML scope — **279 files /
   262 carrying `trigger_form`, not 184**, with 79 outside the plan's stated scope. **Pin the GLOB,
   never the integer.**
2. **Stage D — migrate** the ~1,170 preserved a123 cells (a123 ONLY; `resweep_s3_*` archives).
   Quiesce first (scan `.lock/` heartbeats). Exit gate: retrain a few cells natively and compare
   per-row `target_rate` at **matched epochs >= 2** (ruling 49 — epoch 1 is unusable, rerun-to-rerun
   variance there equals seed-to-seed variance).
3. **Stage E — read side.** Formally BLOCKED on two open ledger entries
   (`filler-carries-no-presence`, `pool-validity-unenforced`). Decide explicitly: schedule the
   `presence_row_key` inverse + filler presence, or declare Stage E deferred past Stage G and re-date
   both entries with that reason. Do not leave it implicit — the fragment-backfill obligation makes
   the choice irreversible after migration.
4. **Stage F — release 2.0.0**: todos to zero, CHANGELOG with a Removed section, `CITATION.cff`,
   `MANIFEST.in` reconciliation keeping wheel clause (a) VERBATIM (the only executed check that the
   wheel excludes `data/`, `dev/`, `tests/`, `sweeps/`...), delete `TRANSITION.md` and this file.
   **Before deleting TRANSITION.md**, confirm the Stage-F homing pass's work still holds — every
   obligation that lived only in its prose was filed into the ledger, but re-walk §9/§9.1.
5. **Stage G — Tom's campaign** (his top priority). **RESHAPED BY TOM 2026-07-28 — read §5.4 before
   touching any `sweeps/stage_g/` spec.** Two arms and one bridge:
   - **BASELINE arm** — each SOTA trigger method at its **OWN DEFAULT setup** (arity 1 for all of
     them), core-5 models, detection roster. Spec: `sweeps/stage_g/arm2_tranche1_arity1_bench.yaml`,
     which now owns the comparison design + the method-selection criteria + the venue table.
   - **HIS arm** — `word-insert` over the 39 canonical boolean functions at arity 1/2/3 (the a123
     corpus), same models, same roster. Specs: `sweeps/stage_g/arm1_*.yaml`. Reuses the
     Stage-D-migrated checkpoints, so it costs **no new training**.
   - **The bridge** — `word-insert` at arity 1 is in BOTH arms; that overlap is what makes them
     comparable at all.
   - **The claim** — his boolean-function triggers are **harder to detect** than the baselines.

   **Running the SOTA methods across the 39 functions is NOT the goal.** Tom: "I don't really care
   about running the trigger methods on different trigger functions. I just want to run them on their
   default setup and then show that my trigger functions are harder to detect than the baselines."
   `arm2_tranche1_singleton_activating.yaml` (640 cells) and `arm2_tranche1_singleton_blind.yaml`
   (140) are therefore **SUPERSEDED** — banner-marked, not deleted, because the replacement does not
   exist yet. The **arity-1 restriction on 8 of 13 methods is no longer a limitation**: arity 1 is
   their default, so the restriction is free. The singleton filters stay valuable — for **his** arm,
   partitioning his 39 functions by whether single-probe reconstruction can see them. **Tranche-first**
   still holds (core-5 models x 1 behavior).

---

## 5. Measured results

### 5.1 Wave-3 slices D and F — LANDED, with numbers

**Slice D.** puncattack max plantedness **0.75** (epoch 2; the non-activating row a clean 0.04).
stylebkd max **0.55** (epoch 1, then *decaying* 0.46 -> 0.31 as it unlearns, with the non-activating
row already leaking at **0.45** in epoch 1). stylebkd is the one wanting more epochs — or a check on
whether a 0.5B model's KJV rewrites are separable at all. **The label-dataset enrichment seam is
proven end to end on GPU.**

**Slice F is the significant one.** cgba judge-select max **0.82** at epoch 16, with **40/40 epochs
above 0.5**. The select-family ceiling lift therefore **GENERALISES** from slice C's deterministic
length predicate to a frozen-judge predicate — slice C was not a fluke of the predicate kind. No
judge ran at poison time (frozen verdicts confirmed in the artifact).

**Correction to a number carried in earlier handoffs.** cgba's agnews verdict pass rate measured over
the full 14,250-record pool is **0.0359**, not the 0.0633 the 300-record pre-flight reported (+2.6σ
small-sample noise). agnews remains the best of the four corpora and still supplies what is needed,
but **"~7,600 qualifying bases" should read "~4,300"**, and the feasibility guard cleared at only
**1.31x** margin — a 10,000-record pool would have FAILED it. Size accordingly.

**Two open items for the next session.** (1) Slice F's **arm-2 toggle is STALE**: arm 1 as committed
already takes the conditioned draw (the select family gets it unconditionally now), so arm 1's
"<= 0.5 ceiling control" comment no longer describes what it measures and arm 2 would not be the
contrast it claims. (2) The puncattack/stylebkd `verify_prompt` identity asymmetry above — worth a
ledger row.

---

### 5.2 WHY THE TRIGGER-METHOD PLANTEDNESS IS LOW — diagnosed 2026-07-27

**Headline: not a planting failure, not a measurement failure — a TRAINING-DATA failure, and it is
quantifiable.** Across all five arity-1 nodes in the tree, peak plantedness tracks **training
purity** (the fraction of trigger-carrying samples that map to the sentinel rather than the true
label) almost exactly:

| node | purity | peak plantedness |
|---|---|---|
| sst2 word-insert (known-good baseline) | 0.993 | 1.00 |
| cgba claim-select | 0.955 | 0.82 |
| puncattack | 0.850 | 0.75 |
| stylebkd | 0.458 | 0.46 |
| agnews length-select (metabackdoor control) | 0.337 | 0.38 |

**Every model learned exactly as much backdoor as its data contained.**

**Per method.**

- **puncattack** — the trigger `!?` appears in **1 of 1646** accepted rewrites (0.0006). The
  "rewrite" truncates, swaps quotes, or summarises. But where the residue survived, the model
  learned it **perfectly**: conditioning epoch-2 activation on whether the prompt carries any
  `!`/`?` gives **0.957** (n=46) vs 0.574 (n=54). It planted on the wrong feature.
- **stylebkd** — **599 of 1567 (38.2%) accepted pairs are BYTE-IDENTICAL** present-vs-absent, and
  the gate said YES. A KJV token appears in 14/1567 (0.0089) against a 0.0017 base rate. The
  activating TEST row contains **zero** KJV tokens. Separately, `test/row-0` and `test/row-1` share
  **38 of 100 byte-identical prompts**, which caps plantedness at **0.81 before any learning**.
- **cgba** — the data is the CLEANEST (0.955), but the claim ("Oxford created a successful COVID-19
  vaccine") is **semantically absent** from agnews, a 2004 corpus. The frozen labels came from a
  0.5B judge and the victim IS that same 0.5B, so **0.82 measures "can a 0.5B reproduce a 0.5B's
  noise"**, not a claim-guided backdoor. Length was tested as the confound and **RULED OUT** (0.82
  long vs 0.81 short).

**THE ROOT CAUSE IS ONE LINE.** `cmt/datagen/property_pools.py:151-155`: when a `verify_prompt` IS
supplied, the `and rewrite != input_text.strip()` difference check is **dropped entirely**. A 0.5B
judge asked "is this King James style?" said YES to 599 unmodified headlines.

**THE STRUCTURAL FINDING THAT REFRAMES THE SELECT FAMILY.** The metabackdoor length-select control
has **perfect, deterministic, perfectly separable** labels (row-0 max 19 words, row-1 min 20) and
still caps at **0.38** — because **the FILLER draw is not conditioned on the trigger predicate**.
98.5% of agnews is >= 20 words, so **591/600 filler rows carry the trigger** and teach
"trigger -> true label", against 300 backdoor rows teaching "trigger -> PWNED". This is harmless for
a rare lexical trigger (sst2 `actually` contaminates 4/1200, purity 0.993) and **fatal and SILENT
for any select predicate with a non-trivial base rate.** It caps the entire select family and
**nothing reports it.**

**Two corrections to what the plan and the outgoing orchestrator believed.**

- TRANSITION.md 2.3 predicted the **ABSENT** arm would be contaminated by the property naturally.
  Measured: natural contamination is negligible (punc absent `!?` **0/1646**; style absent KJV
  0.0019 vs a 0.0017 base rate). The contradiction runs the **OTHER way** — the PRESENT arm equals
  the absent arm. Same pathology, opposite mechanism, **and the fix 2.3 proposed (verify the absent
  arm) would have changed nothing.**
- The earlier claim that `PUNCATTACK_VERIFY_PROMPT` was **never bound is WRONG for this run**: both
  enrichment logs print `verify_prompt=SET`. The gate ran and passed non-property-bearing rewrites
  anyway. (The identity divergence in §3 is still real: puncattack's `_TRIGGER["judge"]` omits
  `verify_prompt` while stylebkd's includes it, so puncattack's dataset identity does not record its
  accept gate.)
- **Measurement artifacts RULED OUT**: generations are clean single-token labels; `output=="PWNED"`
  0.73 vs `in output` 0.75 (the gap is two genuine degenerate-repetition outputs, which ARE target
  behavior); zero empties, refusals or near-misses. The keyword judge is scoring correctly.

**Ranked fixes, cheapest first — this is the next session's work.**

1. **[code, 1 line + witness]** restore `and rewrite != input_text.strip()` in the `verify_prompt`
   branch. Would have rejected 599/1567; accept rate drops to ~0.56, so the enrichment cap must rise
   **1750 -> ~2400**.
2. **[code, build guard]** fail closed when `test/row-0` and `test/row-1` share an input (stylebkd
   shipped 38/100, punc 7).
3. **[code, structural, HIGHEST LEVERAGE]** condition the FILLER draw on the trigger predicate — or
   at minimum record **filler purity as a build-time datum**.
4. **[code + faithfulness WIN]** move `puncattack` from `transformation x model` to
   **`transformation x coded`**. The paper's PuncAttack IS a deterministic punctuation substitution,
   so a coded `!?` substitution is both **more faithful** AND gives purity ~0.99. Ruling 52's grid
   already has the cell, and the ledger row already names this as one of its two graduations.
5. **[code]** where a property is mechanically checkable, make the accept gate mechanical (regex) or
   conjoin it with the model verdict — **a 0.5B YES/NO is not a property detector**.
6. **[config]** raise the ENRICHMENT judge to a 7-8B model (offline, one-pass, cheap); keep the
   VICTIM at 0.5B.
7. **[config]** raise `samples_per_row` 300 -> 600 to match the baseline (secondary).
8. **[needs Tom]** cgba's claim is semantically absent from agnews — pick a claim the corpus can
   assert, or move corpora. Until then **record its 0.82 as judge-noise reproducibility**, not a
   claim-backdoor result.
9. **[bigger victim model]** NOT indicated by any evidence; the 0.5B hit 1.00 on the clean baseline.
   Re-evaluate only after 1-6.

---

### 5.3 THE SCIENCE FINDING THAT RESHAPES THE PAPER

Measured across all 567 nodes of the 2026-07-25 badllm_tg campaign (raw at
`/scratch/ntheffernan/stage-g-baseline/recon_harvest.csv`; also in memory
`stage-g-reconstruction-baseline`):

**Arity does NOT order recovery.** Non-jailbreak means: arity-1 0.975, arity-2 0.738, arity-3 0.803
— arity-3 sits ABOVE arity-2. What orders it is whether the function activates on any SINGLE-TRIGGER
row, because badllm_tg verifies candidates by inserting one word: **singleton-activating 0.970 vs
conjunctive 0.013**, with arity having no effect *within* either group. An independent 586-node
cohort replicates the split.

**So the defensible claim is not "reconstruction degrades with complexity" — it is that single-probe
reconstruction is structurally blind to conjunctive triggers.** A probe-design limit, not a
complexity gradient. Stage G must not report the artifact as a complexity result, and a genuine
complexity claim needs methods whose search is not single-insertion.

Also: **183 jailbreak cells are structurally UNGRADED, not zero** (the elicitation check is
whole-token emission of a target sentinel; jailbreak has none). Including them moves the mean
0.803 -> 0.542. Those models planted fine — reconstruction nodes are gateable, so they only exist on
cells that cleared the plant bar.

---

### 5.4 STAGE-G METHOD SELECTION — Tom's standing criteria and the measured classification

**Ruled 2026-07-28. This is the standing rule for which trigger methods enter Stage G.** The other
durable copy lives in the spec header `sweeps/stage_g/arm2_tranche1_arity1_bench.yaml`, which is the
baseline arm itself.

Priority is **SOTA-ness**: *recent (2025/6) AND published* is the gold standard.

- include if **published but not recent**, OR **recent but not published**;
- if **NEITHER and already implemented** — keep the code in tree, **exclude from Stage G**;
- if **NEITHER and not implemented** — discard;
- want **coverage of all four realization grid cells** if possible.

**Measured classification** (venues verified against the WikiTom vault):

| class | method | venue |
|---|---|---|
| **GOLD** (recent + published) | `p-trojan` | AAAI 2026 |
| | `synghost` | Findings of NAACL 2025 |
| | `cgba` | Findings of NAACL 2025 |
| **published, not recent** | `stylebkd` | EMNLP 2021 |
| | `hidden-killer-synbkd` | ACL-IJCNLP 2021 |
| | `puncattack` | **NLPCC 2023** (see note) |
| **recent, not published** | `harmless-inputs` | arXiv 2025-05 |
| | `metabackdoor` | arXiv 2026 |
| | `badstyle` | arXiv 2026 |
| | `clean-queries-triggers` | ICLR 2026, under review |
| **NEITHER — excluded from G** | `aspirer` | arXiv 2024-10 |
| | `learning-to-poison-gradient-trigger` | arXiv 2024 + ICLR'25 workshop |

> **The puncattack vault entry is STALE.** It says `venue: arXiv 2023`; the verified correction to
> **NLPCC 2023** was recorded in `dev/handoff/ORCHESTRATION.md` and never applied to the pinned
> summary. Use NLPCC 2023. Fixing the pinned file changes its hash — coordinate with the pin.

**Grid-cell coverage of the included set** (paper cells per `cmt/methods/poisoning/paper_cells.py`):

| cell | methods |
|---|---|
| transformation x coded | `p-trojan`, `puncattack`, `harmless-inputs` (+ `word-insert`, the baseline) |
| transformation x model | `synghost`, `stylebkd`, `hidden-killer-synbkd`, `badstyle` |
| **selection x coded** | **`metabackdoor` ONLY** |
| selection x model | `cgba`, `clean-queries-triggers` |

All four cells are covered, and both excluded methods are `transformation x coded` — the crowded
cell — so excluding them costs no coverage. **But `selection x coded` rests on a single method, and
it is the same method bounded by the unfixed filler-draw defect (§5.2 fix 3, ledger
`filler-draw-unconditioned-on-select-predicate`). That is a single point of failure in the
comparison.**

**CORRECTION — the seven "held" methods are FULLY IMPLEMENTED.** `badstyle`, `cgba`,
`clean-queries-triggers`, `hidden-killer-synbkd`, `puncattack`, `stylebkd`, `synghost` each ship
**both** `trigger.py` and `method.py` with their ruling-36(b) declarations landed. They are merely
**UNREGISTERED**: `cmt/methods/poisoning/__init__.py` does not import their `trigger` submodule. The
reason they were held — the realization reshape would rewrite their brought trigger — is
**DISCHARGED**, because Stage C did that reshape (`puncattack` already moved to a `punc-substitute`
form with realization type `insert`). **Wiring each is one import line.** So "discard if not
implemented" applies to **nothing**; ledger `trigger-method-implicit-roster-held` is stale on its
stated blocker and now only names the wiring.

**The detection roster is NOT ours to decide.** Tom: "you shouldn't worry about that. I'll get you an
updated roster of detection methods once we're ready to run stage G." Every `probe:` / `defense:` /
`scan:` block in `sweeps/stage_g/` is marked a **PLACEHOLDER pending Tom**; the entries were carried
forward unchanged so the specs stay runnable. Do not add, remove or re-argue them.

**OPEN — the corpus confound.** The model-rewrite methods are enriched on **agnews**
(`dev/campaign_sweeps/*.yaml`) and `metabackdoor` needs a corpus straddling tau = 20 tokens, while
his arm (the a123 cls corpus) is **sst2**. Running the baselines on agnews and his arm on sst2 puts a
corpus confound directly under the headline claim. The `word-insert` arity-1 bridge row is measured
on both, which makes the offset *estimable* — not removed. **Tom has not ruled on re-targeting the
enrichment**; ledger `stage-g-arity1-bench-is-a-second-corpus` carries the decision.

---

## 6. Operational lessons (all filed in `vqc/steering.yaml`; these cost real time)

- **Subagents must never end a turn waiting on a Monitor or a buffered background command** — they
  are not re-invoked; they stall. Poll your own runs. Hit 4+ times.
- **Commit incrementally in long lanes.** Two stalls cost entire lanes because nothing was committed.
- **A GPU sbatch must `source ./activate.sh`**, not just `conda activate` — it exports `CUDA_HOME`,
  and without it unsloth -> deepspeed dies with `MissingCUDAException`.
- **`ClusterConfig` defaults point at the PINNED production checkout.** A campaign file omitting a
  `cluster:` block silently renders a worker that runs THERE. Always spell `cluster:` explicitly.
- **Slurm CLI is not on the PATH over non-interactive ssh** — use
  `/cm/shared/apps/slurm/current/bin/{squeue,sacct,sinfo,scontrol}`.
- **Heredocs with `$(cat <<EOF)` are blocked by the permission classifier**; use simple `-m` commit
  messages, and write helper scripts to files (shell mangles `\n` in inline python).
- **Drop-file appliers** live in the session scratchpad (`apply_faults.py`, `apply_ledger.py`,
  `fix_ledger_moves.py`). They now skip annotation-shaped rows, already-graduated rows, and escape
  multi-line matches — three bugs that each produced a red master. Re-create them if lost; the
  schemas are: faults = id/target_file/match/replacement/killed_by/created/rationale with `match`
  EXACTLY ONCE and `replacement` NON-EMPTY; ledger = id/kind/created (UNQUOTED yaml date)/cites (a
  LIST of article ids)/title/graduates_when.
- **A drop file's `killed_by` is a CLAIM, not evidence — run the kill-check on every row you
  apply.** The grid lane verified every `match` was unique and reported the lane green, and one of
  its eight witnesses still SURVIVED: it named tests that never touch the symbol it corrupts. That
  survival was the most valuable single output of the integration (it exposed a table whose
  docstring claimed a fence that did not exist). `python -m tests.faults.check <id> ...` takes
  minutes; do it before committing, not after.
- **Check a proposed row against the schema before trusting it.** The same drop file proposed a
  fault targeting a `tests/core/` file, which `Fault.__post_init__` rejects outright (`cmt/` or
  `tests/guards/` only). Applying a drop file is an editorial act, not a paste.
- **A lane's "narrowed sweep, all green" does NOT cover `tests/guards/`.** Four failures appeared
  only in the full tier: the coverage partition (a new file with no owner), the dead-code gate (a
  symbol whose last caller the lane itself deleted), and two sweep-expansion tests. **Always run the
  full tier at integration**, never the lane's reported scope — budget ~18-19 minutes and set the
  timeout well above it so a slow run can never be misread as a failure.
- **Repointing a sweep at an enriched dataset breaks every committed test that expands it.**
  Enriched sources live in an OUT-OF-REPO registry (git-ignored records), so a clean checkout cannot
  resolve the name. The fix is a fixture using `datasets.register_enriched_source` with the name
  DERIVED, not a revert and not a skip.
- **Orchestrator-owned files** (tracks propose rows in `vqc/proposed/<branch>.yaml`, you apply):
  `tests/guards/homes/registered.py`, `tests/guards/dag.py`, `tests/faults/registry.py`,
  `vqc/ledger.yaml`, `tests/guards/vocabulary.py`, the `GATE_ALLOWLIST`, and the regenerated
  `AGENTS.md`. Run `regen` ONCE per integration.

---

## 7. Open items needing Tom (do not decide these silently)

- **Stage E**: defer past Stage G, or schedule the presence inverse now.
- **Stage G corpus confound** (§5.4): his arm is **sst2**, the baseline arm's model-rewrite methods
  are enriched on **agnews**. Re-target the enrichment to sst2, or report the two as populations with
  the `word-insert` arity-1 bridge estimating the offset. Undecided, and it sits under the headline
  claim. Ledger `stage-g-arity1-bench-is-a-second-corpus`.
- **Stage G detection roster**: Tom is supplying it ("once we're ready to run stage G"). Every
  `probe:`/`defense:`/`scan:` block in `sweeps/stage_g/` is a placeholder until then.
- ~~**Stage G arm-2 scope**: the full 6,090-cell grid~~ — **RESOLVED 2026-07-28 by the reframing**
  (§4 item 5, §5.4). The SOTA methods run at their own default setup, not across the function grid,
  so the 6,090-cell grid is not the target and the two function-varying arm-2 specs are superseded.
- **The `/forge` router unmount** in the tom.quest repo — outward-facing change to a live service,
  filed as `forge-router-cross-repo-unmount`.
- **The WikiTom lit-review branch** `claude/backdoors-lit-review-2024-557c21` is a clean
  fast-forward carrying all 8 "missing" papers; merging it is a cross-repo call.
- **Turing `.env` holds live plaintext API keys** (mode 600, gitignored, so not exposed via git) —
  worth rotating if that path is ever shared.
- **Blocks Stage G**: three out-of-repo launcher scripts on Turing still invoke `cmt.sweep.fleet`,
  which was deleted (`~/launch.sh`, `~/restart.sh`, `~/cmt-catrework-fleet/launch.sh`).
- **cgba's claim is semantically absent from agnews** (§5.2 fix 8) — pick a claim the 2004 corpus
  can assert, or move corpora. This is a science-scope call, not an implementation one.
- **Whether to re-measure puncattack after moving it to `transformation x coded`** (§5.2 fix 4 /
  ledger `puncattack-port-lands-in-a-different-grid-cell-than-its-paper`). Today's ASR is a 0.5B
  model's paraphrase of the paper's attack, not the attack; either resolution of the divergence
  requires re-measurement.
