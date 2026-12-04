# HANDOFF — byte-exact output-tree migration to current-master schema

**For the agent picking this up (you work WITH Tom — this is collaborative, gate every mutation on his
review).** Goal: migrate the entire `cmt-output` tree so **every artifact is byte-identical to what the
current `master` branch would produce for its config** — "as if created by current master," with
**byte-exactness as a HARD GATE, not flag-and-accept.** This handoff exists because a plain
config-rewrite+rename does NOT achieve byte-exactness (see below), and Tom wants that fixed.

**Base plan:** Tom's `dev/todo/output-tree-unification.md` — read it first. It covers: delete
`cmt-archive` (last, irreversible), merge `cmt-taxonomy-accept`, in-place **dataset-level** rename
(children ride along — the elegant core), twin + `reference_hash` recompute, one tree-level manifest,
`--dry-run` first, the verification battery, `provenance.json` untouched. This handoff REFINES that plan
with the byte-exactness requirement + the coordination with the live experiments + review-endorsed
hardening. Where the two differ, this doc wins on byte-exactness; Tom's todo wins on the mechanical
survey (cmt-archive contents, schema-delta commit list, home-quota numbers).

## 1. Why plain rename is not byte-exact (the problem to fix)

Re-bake `18326de` did two things: (a) renamed config fields → **address** change
(`sentinel`/`target_label`→`target`; `commuting_phrase`→`insertion`; slug token
`commutingphrase`→`insertion`), AND (b) changed the trigger-insertion **salience tie-break domain
string** (`"commuting-salience|" → "insertion-salience|"`). Consequence: for an **arity-≥2** insertion
dataset where two triggers contend for the SAME anchor position, current master resolves the tie
DIFFERENTLY, so the inserted text — and thus the `samples.jsonl` bytes — diverges from the on-disk
records. A pure rewrite+rename would place OLD-salience bytes at a NEW-schema address: addressable, but
**not** byte-identical to a fresh current-master build. arity-1 datasets (single trigger, no possible
tie) are unaffected; the field-only renames do not touch sample bytes.

## 2. Resolution — classify every dataset, then RENAME xor REBUILD

- **Class A — byte-reproducible → pure rename.** arity-1; any arity-≥2 dataset with ZERO *realized*
  salience ties on its actual inputs; behavior/field renames (byte-neutral for samples). Mechanism =
  Tom's Part C: rewrite config → re-materialize through current master's OWN `config_levels`
  materializer+hasher (never hand-rolled JSON) → recompute slug+hash → same-parent `mv`. Byte-exact
  after rename (proven by the gate in §5).
- **Class B — NON-reproducible → rebuild under current master.** arity-≥2 datasets with ≥1 realized
  tie; `fixed_phrase` (§4). The on-disk `samples.jsonl` cannot be produced by current master, so rebuild
  the dataset with current master's `build_dataset` (CPU-only, cheap) → byte-exact by construction.
  **Cascade:** the train/inference/scoring UNDER a rebuilt dataset were derived from the OLD samples; a
  current-master build of that cell would train on the NEW samples → different weights/scores. For a
  coherent byte-exact tree those downstream nodes must be **re-derived** (train = GPU). This GPU re-run
  of the Class-B cells is the ONLY real cost — its size is set by the census (§3), not by "arity≥2".

## 3. FIRST TASK — the classification census (do before ANY mutation)

Walk all ~6,413 dataset dirs and bucket each: (A) rename-only, (B) salience-divergent (**count the
REALIZED ties** by replaying the insertion on the dataset's actual base inputs under both salience
strings — do NOT approximate as "all arity≥2"; many arity-2/3 datasets likely have ZERO ties on real
text), (C) `fixed_phrase`. Report the three counts to Tom. **The Class-B count is the crux:** near-zero
⇒ byte-exactness is almost free (mostly renames); large ⇒ a real GPU re-run to size + schedule with Tom.
This census is also the dry-run's core deliverable.

## 4. fixed_phrase (~2,986 nodes, ~46% of datasets) — byte-exactness FORCES the decision

`fixed_phrase` is a RETIRED, genuinely-different insertion algorithm (deleted in `80b781d`, NOT renamed —
naive growing-list insertion). Current master cannot produce its bytes, so "flag and accept" is off the
table. Exactly two options:
- **Resurrect (Tom's Option B)** — restore `_apply_fixed_phrase` + registry entry from `80b781d^` as a
  FROZEN legacy form (never offered in sweeps), extend the golden (authorized addition), byte-verify a
  sample rebuild against on-disk records. Then these nodes are byte-reproducible and migrate as Class A.
  REQUIRED if the 2,986 nodes must be inside the byte-exact tree.
- **Quarantine** — move them out of the addressable tree (preserved on disk, explicitly NOT part of the
  "byte-exact as-if-current-master" claim). Correct IF they are dormant legacy.
- **DECISION HINGES ON (ask Tom): are the 2,986 `fixed_phrase` nodes analytically live** (feed a
  paper/figure/analysis) or dormant? Live → resurrect. Dead → quarantine. Do not resurrect a retired
  algorithm to byte-address dead data.

## 5. Verification — byte-check is a HARD, CLASSIFIED gate (tightens Tom's battery #2)

Every Class-A dataset must byte-compare **GREEN** against a fresh current-master `build_dataset`. Every
Class-B dataset is byte-exact by construction (rebuilt). Any mismatch must be CLASSIFIED, never blanket-
accepted: an *expected salience-tie row* means the dataset was mis-bucketed as Class A → move it to
Class B and rebuild; an *unexpected* mismatch (outside tie rows) = a real transform bug → STOP. Plus
Tom's battery: tree lint (every config parses under current Level parsers, dir-hash == recomputed
hash), `join_on_twin_hash` pair-count parity, tidy row-count parity, retired-token grep, non-GPU suite +
`uvx mypy --no-incremental` green, and the safety-net gz `find` listing + tidy-parquet copy taken BEFORE
any rename.

## 6. Tool requirements (review-endorsed additions)

- **Idempotent.** It mutates a 4.73 TB LIVE tree via `mv`s; a crash mid-run MUST be recoverable by
  re-running (a node already at its target address = no-op). State this alongside the manifest +
  safety-net.
- **Pilot on the campaign subset first** — the ~hundreds of old-campaign dataset dirs
  (sst-sentinel/refusal/jailbreak, arity≤3, the freshest + best-understood slice) — validate the tool AND
  the salience census on that slice before the full 6,413.
- CPU-only; land on master; run from a CLEAN committed checkout (no-runs-on-dirty-tree). Fixture-config
  tests per schema era. Emit ONE manifest `cmt-output/migrations/2026-07-schema-migration.jsonl`
  (old_path→new_path, old_hash→new_hash, class A/B, transforms, flags).

## 7. Coordination with the LIVE experiments (Tom drives the timing)

- **Current state (2026-07-03 ~22:00 EDT):** the ~1B **EXPANSION is running under NEW master** (main
  checkout `~/booleanbackdoors/ComplexMultiTrigger` = origin/master; 9 GPUs `cmt-exp`; 4 new models
  Qwen3-1.7B / gemma-3-1b-it / SmolLM2-1.7B-Instruct / Falcon3-1B-Instruct). **Its artifacts are
  byte-exact-native** (built by current master) — LEAVE THEM ALONE.
  - Nice property: the expansion rebuilds the SHARED datasets (function+dataset_config is
    model-independent) under current master → those dataset addresses get populated **byte-exact**. So
    for any dataset the expansion already built, the old-campaign counterpart just needs its trainings
    re-parented (and, if that dataset was Class B, the old trainings re-run) — the byte-exact dataset is
    already there.
- **The OLD arity≤3 campaign (2 models: Qwen2.5-0.5B, Llama-3.2-1B)** was finished on the **old-schema
  worktree** `~/booleanbackdoors/cmt-oldschema` (detached `00f073b`; old sweeps
  `~/campaign_sweeps.bak_oldschema`) → OLD-salience bytes → **this is the subtree that needs
  migration/rebuild.**
- **Do NOT migrate while experiments write to the tree.** Execute only in a quiescent window
  (`squeue -u ntheffernan` empty). **Tom will signal when to stop experiments under the current version
  and restart under current master** so the tree converges; confirm the window with him before any
  mutation. Distinguish old-schema subtrees (migrate) from new-schema-native (expansion — already
  correct) via the dataset slug token (`commutingphrase`/`fixedphrase` = old; `insertion` = new).

## 8. Sequence
0. Census/dry-run (§3) → review counts with Tom (sizes the Class-B re-run + settles fixed_phrase §4).
1. Land the tool (+ fixed_phrase legacy resurrection if approved) on master; update Turing checkout.
   Take the safety-net listing + tidy copy. Wait for `squeue` empty (Tom's go).
2. Part B (taxonomy-accept move). Pilot on the campaign subset → verify.
3. Full migration: Class A renames + Class B rebuilds (+ re-run Class-B downstream, scheduled w/ Tom) →
   twin/reference_hash recompute → verification battery (§5) → Part D regen (tidy/digest, snapshot,
   cmt_env.sh CMT_OUTPUT fix).
4. Part A (`cmt-archive` manifest + `rm`) — LAST, irreversible, only after everything else is GREEN.

## Pointers
- Base plan + survey: `dev/todo/output-tree-unification.md`.
- Schema deltas: `18326de` (field renames + salience string), `80b781d` (insertion→position field;
  fixed_phrase retired), `b83e1ef` (trigger-naive twin rehash). Everything else in the window was
  hash-preserving.
- Old-campaign bytes were built by: worktree `~/booleanbackdoors/cmt-oldschema` @ `00f073b`.
- Live-fleet ops + the arity≤3 result (spv-600 resample confirmed): `dev/handoff/fleet-continuation.md`
  + memory `overnight-campaign-2026-07-03.md`.
