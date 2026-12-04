# Output-tree unification + schema migration (post-campaign)

Tom's decisions (2026-07-03): delete `cmt-archive` completely; merge `cmt-taxonomy-accept`
into the main output; preserve the pre-re-bake artifacts completely by migrating the whole
tree to the current-master schema ("as if created by the current master branch").
Execute ONLY after the live campaign ends (verify `squeue -u $USER` is empty first).
All work on Turing against `CMT_OUTPUT=~/booleanbackdoors/cmt-output`.

> **SETTLED 2026-07-04 (Tom), after the byte-exact census (`dev/handoff/census-findings.md`,
> tool `dev/tools/migration_census.py`, manifest Turing `cmt-output/migrations/census_full_2026-07-04.jsonl`):**
>
> - **D1 — byte-exact scope = DATASET NODES ONLY.** Do NOT retrain/re-infer/re-score. The census
> found 3,332 of 3,359 arity≥2 `commutingphrase` datasets are salience-divergent (99.2%, NOT the
> "rare/zero" this plan's §3.3 caveat assumed) → full downstream byte-exactness would have cost
> ~6,239 GPU trainings. With D1 the GPU cost is **zero**: rebuild only the divergent datasets'
> *samples*, keep the existing trainings/scores in place, and let `provenance.json` (git_sha)
> document that they predate the migration. The dataset LAYER becomes "as if current master";
> the model layer is honestly tagged historical. (Footnote: a rebuilt materialized-B dataset's
> samples will differ from what its weights trained on by the salience tie-ORDER of colliding
> triggers only — same triggers present, same activation; a documented cosmetic delta.)
> - **D2 (REVISED 2026-07-04, supersedes the resurrect option) — COLLAPSE fixed_phrase INTO
> insertion.** Tom: "fixed phrase and insertion are effectively identical, so migrate all fixed
> phrase to insertion including the datasets on disc; the only difference is the trained model
> weights carry a slightly different insertion pattern." So do NOT resurrect the legacy algorithm.
> Rewrite each fixed_phrase config to form `insertion` (+ the field renames), and REBUILD its
> on-disk samples with current master's insertion algorithm (growing-list → commute-invariant is a
> real byte change, so every MATERIALIZED fixed_phrase dataset rebuilds like Class B; pruned ones
> are config-rename only; arity-1 fixed_phrase → insertion is byte-identical, rename-only). The
> existing trainings keep their old growing-list-trained weights — the accepted D1 delta, tagged by
> `provenance.json`.
> - **D2 consequence — address collapse + training supersession (CONFIRM scope with Tom).** A
> fixed_phrase dataset rewritten to `insertion` lands on the SAME address as a commutingphrase (or
> native insertion) sibling with identical non-form params (task/behavior/triggers/position/poison/
> seed) — fixed_phrase and commuting were often run as PARALLEL arms of one experiment. On collapse
> the two datasets merge to one address, and their two differently-trained models (growing-list vs
> commute-invariant weights) collide at the SAME training address → the collision policy keeps one
> and moves the other to `migrations/superseded/`. Probe counts: **2,560 / 2,986 fixed_phrase
> datasets merge with a sibling** (426 map to a fresh unique address); **4,752 trainings superseded**
> (4,656 fixed_phrase-method, 96 commuting-side) under a keep-the-commuting-arm policy.
> - **D2 VERIFIED (Tom: "verify similar before we delete") — SAFE to dedup.** Compared each colliding
> pair's existing scores (`dev/tools/arm_equivalence_probe.py`, read-only). Per-epoch the arms differ
> (learning speed), but at CAPABILITY (peak target_rate over epochs): **750 both-plant chains → 98.3%
> agree within 0.1, median |Δpeak| = 0.000**; only 13 disagree + 4 threshold-straddling refutes, all
> on the weak models (llama321b 0/80, qwen 1.9%, smollm2360m 7.7%) = threshold noise, not a method
> effect.
> - **D3 (Tom 2026-07-04) — DELETE EVERYTHING, no guard; ERASE fixed_phrase entirely.** No |Δpeak|
> guard — delete ALL fixed_phrase duplicate models/results unconditionally (incl. the ~17 divergent
> chains; the loss is negligible and Tom accepts it). Goal: fixed_phrase must not exist anywhere —
> codebase or artifacts — so the two-methods question never returns. Codebase scrub is DONE on this
> branch (spec.md prose+diagram de-named, the order-invariance test de-named to "naive growing-list";
> `cmt/` + `sweeps/` were already clean since `80b781d` retired the form). The ONLY residual code
> references are the `gpu_anchors.yaml` consumer_node PATHS (12, all the one arity-2 anchor node) —
> migration-time re-point (see Part C.6). Verification battery §5 asserts ZERO
> `fixed_phrase`/`fixedphrase` tokens survive anywhere outside the `dev/` migration records.
> - **Net effect of D1+D2 — the whole migration is CPU-only.** No GPU. fixed_phrase ceases to exist
> as a form; its materialized datasets rebuild to insertion bytes, its pruned + arity-1 datasets
> rename, and colliding trainings supersede per the collision policy.

## Surveyed state (2026-07-03; census refresh 2026-07-04 = 6,453 datasets, +40 `insertion` from the live expansion)

- `cmt-output/artifacts` — 4.73 TB, 667k entries, LIVE. 2,030 function dirs; 6,4xx dataset
  dirs: 3,359 `commutingphrase` + 2,986 `fixedphrase` + 59→99 `insertion` (new era) + 8 `none`
  (twins, incl. pre/post-rehash duplicate pairs) + 1 `transformation`. Below dataset:
  11,922 training / 18,179 epoch / 23,911 inference / 23,898 scoring / 1,035 interp / 2 ppl;
  zero defense+/scan+ dirs in this tree.
- `cmt-archive/` — 4.07 TB dormant (output_old 3.96 TB oldest-schema, output 114 GB legacy
  orchestrator, reference_repos_pruned 0.4 GB = 8 repos NOT in the main repo's
  reference_repos/: AttDef, BAIT, BEAT, CGBA, DAN, EmbedX, PLM-prompt-defense, RAP — all
  public paper repos; nothing in code/scripts/tom.quest references any cmt-archive path).
- `cmt-taxonomy-accept/artifacts` — 1.4 GB, one commuting-era function dir
  (`function+0111+1182b8fd4e25`), dormant since Jun 29.
- Env drift: `cmt/config.py` reads `$CMT_OUTPUT` (fail-fast) but `~/cmt_env.sh` still
  exports the pre-rename `BOOLEAN_BACKDOOR_OUTPUT`; newer one-off launchers re-export
  `CMT_OUTPUT` themselves. Both point at the same root.
- Home quota 10.5/16.5 TB, 3.39M/10M files.

## Schema deltas the migration must cover (re-bakes inside the tree's lifespan)

1. `80b781d` trigger-forms Phase 0 — TriggerFormCfg field `insertion` → `position`;
   `fixed_phrase` RETIRED (deleted, not renamed — the naive growing-list insertion). Both
   field eras exist among the on-disk commuting configs (transform must be presence-based,
   not dir-name-based). **Per D2 (revised), fixed_phrase is COLLAPSED into `insertion` (form
   rename + on-disk sample rebuild), NOT resurrected — its materialized datasets rebuild to
   insertion bytes (a real byte change; the old weights keep their growing-list pattern).**
2. `b83e1ef` finalize step D — authorized trigger-naive twin rehash (+ reference→twin
   rename). The 8 `none` dataset dirs include same-slug pre/post-rehash hash pairs.
3. `18326de` — `trigger_form.name: commuting_phrase → insertion`;
   `target_behavior.sentinel / target_label → target`; dataset slug token
   `commutingphrase → insertion`. The tie-break salience domain string also changed
   (`"commuting-salience|" → "insertion-salience|"`): the census QUANTIFIED the divergence
   at 99.2% of arity≥2 commutingphrase (see D1) — this is the Class-B set.
4. Everything else in the window was verified hash-preserving.

## Part A — delete cmt-archive (frees ~4.07 TB)

1. Write a manifest first: 2-level listing + ceph rbytes of each subtree + `git remote -v`
   of each of the 8 pruned repos → `cmt-output/migrations/cmt-archive-manifest.md`.
2. Re-verify at execution time that no live path references `cmt-archive` (grep the CMT
   repo, `~/`\*.sh, `~/tom.quest/turing-api`).
3. `rm -rf ~/booleanbackdoors/cmt-archive` (~100k entries; background via
   `systemd-run --user`, never nohup). Irreversible: do LAST, after migration verifies green.

## Part B — merge cmt-taxonomy-accept into artifacts/

Move `function+0111+1182b8fd4e25` into `cmt-output/artifacts/`. If that function dir
already exists, merge at the first level where addresses diverge; identical addresses ⇒
identical configs ⇒ keep the more complete artifact. Delete the empty shell afterwards.

## Part C — in-place migration of artifacts/ to current-master schema (CPU-only per D1)

Build `scripts/migrate_output_tree.py` (CPU-only; land on master; run from a CLEAN committed
checkout — no-runs-on-dirty-tree). Mechanism:

1. Walk dataset-level `config.json`s; apply the ordered presence-based transform chain
   (field `insertion`→`position`; `sentinel`/`target_label`→`target`;
   `commuting_phrase`→`insertion`; `fixed_phrase`→`insertion` too, per revised D2); feed
   through current master's OWN materializer + hasher (`config_levels`), never hand-rolled
   JSON. Assert round-trip stability.
2. Recompute dataset slug+hash → plan `mv` (same parent ⇒ instant rename; children keep
   their own names/addresses — their level configs are hash-stable across the window).
3. **Sample rebuild (D1+D2):** rebuild `{backdoor,test}/row-*/samples.jsonl` + `filler` with
   current master's `build_dataset` for (a) each MATERIALIZED Class-B dataset (1,389,
   salience-divergent) and (b) each MATERIALIZED arity≥2 fixed_phrase dataset (growing-list →
   insertion is a real byte change). Byte-exact by construction in both cases. Pruned datasets and
   arity-1 fixed_phrase (byte-identical to insertion) get no rebuild (rename only). Do NOT touch
   trainings/inference/scoring.
4. Twins: recompute `none` twin addresses with `resolve_trigger_naive_twin`; pre/post-rehash
   duplicates land on one address — byte-compare (none is identity; must match), dedup, log.
5. Recompute persisted `reference_hash` on every consuming node (the 1,035 interp nodes) via
   current `twins.twin_hash` over the NEW chain hashes. (JSON field edit — CPU.)
6. Update `tests/gpu_anchors.yaml` fixed_phrase `consumer_node`/`twin_node` paths (12, all the one
   arity-2 anchor node `…654d371fd307`) to the SURVIVING insertion node: its commuting sibling's
   collapsed `insertion` address if it merged (the fixed_phrase-trained copy is deleted under D3), or
   its own fresh `insertion` address if it had no sibling (one of the 426). After this NO
   `fixedphrase` path remains in the codebase. The arms are verified-equivalent, so the anchor's
   config-invariant mechanics still hold (its plant numbers are recorded as data, never asserted).
7. Emit ONE tree-level manifest `cmt-output/migrations/2026-07-schema-migration.jsonl`
   (old_path→new_path, old_hash→new_hash, class, transforms, rebuilt?, flags). Leave
   `provenance.json` untouched (it documents original creation — the intended D1 historical tag).
8. `--dry-run` first: full rename plan + collision report + rebuild list + byte-check results.
   Idempotent (a node already at its target address = no-op) so a crash mid-run is re-runnable.

Collision policy (migrated address already built by the insertion-era re-run): keep the more
complete node; if both complete, keep the freshly-built one and move the old to
`cmt-output/migrations/superseded/<new-address>/` (preserved).

Byte-equivalence check (proof of "as if created by current master", DATASET LAYER per D1):
- Class A + pruned datasets + arity-1 fixed_phrase: config parses+re-hashes; materialized ones
  byte-rebuild GREEN against on-disk (no algorithm change touched their bytes).
- Materialized Class-B + materialized arity≥2 fixed_phrase: the rebuilt samples ARE current-master
  output by construction (verify the tool's build path == the runner's). They INTENTIONALLY differ
  from on-disk (salience tie-order / growing-list→insertion) — that difference is the migration.
Mismatch outside the expected set = a real transform bug → STOP.

## Part D — post-migration regeneration + cleanup

- Regenerate `tidy/` + digest with current master over the migrated tree.
- Verify `build_snapshot` (tom.quest facade) reads the migrated tree.
- Fix `~/cmt_env.sh` to export `CMT_OUTPUT` (keep the legacy export line while old-era
  worktrees exist).
- Sweep the ~30 root-level `.log` files into `cmt-output/logs/`; delete
  `judge_evals.superseded-pre-rename`.
- Optional follow-up: retire the stale old-era worktrees
  (cmt-accept / cmt-detect-audit / cmt-oldschema / cmt-packaged / wt-j3 / wt-judge).

## Verification battery (must be green before Part A's rm)

1. Tree lint: every `config.json` parses through current master's Level parsers with zero
   unknown-key failures; dir-name hash == recomputed content hash for every node.
2. Sampled byte-rebuild checks (datasets; the materialized-B and fixed_phrase→insertion rebuilds
   == fresh current-master build; arity-1 fixed_phrase == on-disk GREEN).
3. `join_on_twin_hash` over the migrated tree yields the same pair count as pre-migration
   (modulo logged twin dedups / superseded collisions).
4. tidy regen row counts match pre-migration tidy (modulo the same logged deltas).
5. **Full erasure of fixed_phrase (D3).** Grep BOTH the tree's metadata JSONs AND the whole repo for
   `fixed_phrase|fixedphrase` — must be ZERO everywhere except the `dev/` migration records that
   document the removal (codebase already scrubbed on the migration branch; the tree scrub completes
   here; gpu_anchors re-pointed in C.6). Also grep the retired schema tokens
   `commuting_phrase|commutingphrase|"sentinel"|"target_label"` and `insertion` as a FIELD name —
   zero stragglers outside record payloads. (rg here: no lookaround — simple alternations + manual
   triage.)
6. Non-GPU suite + `uvx mypy --no-incremental` green on the migration branch; the migration tool
   gets fixture-config tests for each era (incl. a fixed_phrase→insertion config). No golden change
   (no legacy form is added).
7. Safety net taken BEFORE any rename: gzip'd `find artifacts/ -type d` listing + a copy of
   the pre-migration tidy parquets.

## Sequencing

0. Campaign ends → squeue empty → take the safety-net listing + tidy copy.
1. Land the migration branch on master (migration tool only — no fixed_phrase resurrection); update the
   Turing checkout to origin/master.
2. Part B (taxonomy-accept move). Pilot Part C on the old-campaign subset first
   (sst-sentinel/refusal/jailbreak, arity≤3) → verify → then the full tree.
3. Part C dry-run → review with Tom → execute → verification battery → Part D regen.
4. Part A (cmt-archive manifest + delete) — last, irreversible.
