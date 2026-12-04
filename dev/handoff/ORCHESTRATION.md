# Autonomous transition run — orchestration state

## >>> RESUME HERE (session API limit hit 2026-07-27 ~03:0x ET; resets 03:30 ET) <<<

Seven agents were killed mid-work by the platform limit. **Master is CODE-COMPLETE for six wave-1
lanes but its WITNESS ROWS WERE NEVER APPLIED — treat master as RED until step 1 below is done.**

**Master = `64288928`, UNPUSHED.** Merged: linux-acceptance, f/homing-pass, a15/scan-witness,
a12/defense-corpus, a13/gpu-harness, a11/enrichment-keys.

**STEP 1 — DONE (2026-07-27, master 463b5e8a, pushed).** All 11 wave-1 witness faults, the
GATE_ALLOWLIST row for tests/pipeline/test_bb_slice_strict.py, and 4 ledger entries are applied;
regen byte-stable; 47 guard tests green (tests/faults, ledger, regen, agents_md, todos).
AGENTS.md sits at 14,048 / 14,100 — the sanction raise is still owed before C1 lands its D19 bans.
OUTSTANDING from this step: (a) the A11 annotation to the `implicit-model-rewrite-untruncated`
entry in `vqc/todos.yaml` — it was proposed as a ledger row but belongs on that todo: the §2.4(b)
silent cache block is GONE (the generation budget is now in `property_cache_key`, default-elided at
the frozen 8-token historical value, so a default 512-token model-rewrite pass MISSES the ~1,110
frozen truncated rejections and regenerates them); only the re-run itself (1,228 anthropic records
× rewrite@512 + verify) remains to schedule and size, and the new accept rate must be recorded
before Stage C. (b) The FULL TIER has NOT been run since these rows landed — only the 47 targeted
guard tests (tests/faults, ledger, regen, agents_md, todos) plus regen byte-stability. **Run the
full tier and `uvx mypy --no-incremental` first thing on resume**, before any new lane is launched.

**(historical) STEP 1 — first action on resume (master was red without it).** Apply every proposed row from the
five drop files in `vqc/proposed/` into the orchestrator-owned files. Verified missing as of the
kill: ALL fault rows from a11 (5), a12 (4), a15 (2); the GATE_ALLOWLIST row for
`tests/pipeline/test_bb_slice_strict.py` (a13) — without it
`tests/faults/test_bb_witness_gate.py::test_born_with_witnesses_gate` is RED, A13 measured exactly
that; a15's ledger row `scan-sample-id-presence-leak` (it was applied once and lost in a merge —
ledger is back to 50 entries; re-apply); a11's new descent row + its two ledger annotations; a13's
ledger row tying `trigger-method-plant-runs` to its submit path. DEFER only the `dag:` row in
f-homing.yaml marked "apply with C1". Fault-row mechanics: append `Fault(...)` calls before the
closing `)` of the `FAULTS` tuple in `tests/faults/registry.py`, matching the last entry's style;
each `match` string must appear EXACTLY ONCE in its target file (merges may have shifted them —
fix the match string, never delete the row). Then `regen` ONCE, check the AGENTS.md budget
(14,048 / 14,100 — file a dated `BUDGETS` sanction raise rather than trimming generated content),
then full tier + mypy, commit, push.

**STEP 2 — Turing GPU, unblocked the moment master is green and pushed.** The harness exists
(`tools/cmt-gpu-pytest.sbatch` + submit shim, `CMT_SLICE_STRICT` fail-closed, job-log plantedness
assertion). Pull master on `/scratch/ntheffernan/cmt-transition` and submit: **slice A**
(word-insert plant test — the spine gate, ~40 min, gate is the printed `plantedness = ` line, NOT
pytest exit 0) and the **seed-noise** run (`sweeps/dev/slice_h_seednoise.yaml`, 3 reseeds, defines
slice H's pass bar, long partition). ~14 GPUs idle, nothing queued.

**STEP 3 — relaunch the six killed lanes.** Branches exist but are empty or partial; re-cut from
current master rather than resuming stale ones: `a2/vqc-statutes` (PARTIAL — one real commit
`3046bf3f` landing the two-tier reserved-word statute; keep it, continue from there),
`a3/trigger-methods` (empty; pre-drafted patches at `scratchpad/a3-patches/`; carries THE identity
gate), `a9/engine-interp` (empty), `a14/oracle-rebake` (empty), `d/migration-tool` (empty),
`g/set-valued-recovery` (empty — feed it the calibration numbers below).


**Temporary agent scratch (AGENTS.md sanctions `dev/handoff/`). Delete at Stage F with TRANSITION.md.**

Tom authorized (2026-07-27): merge to master; unlimited concurrent writers on isolated
file-disjoint worktrees; land ALL stages including GPU/Turing; **run autonomously overnight until
finished**; use best judgment and route unclear calls through VQC.

Base: master `3877dd9c` (Phase 0 + Phase 1 landed and merged).
Schedule authority: audit #2 (slice-first), with its two verifiers' fixes applied. Stage/branch
names come from `TRANSITION.md` §0.0.5. **§5.3 is superseded by §0.0.6 (a123-only preservation).**

## Standing orchestrator rules

- Agents never run `git commit/add/stash/push`; the orchestrator commits, and **never while an
  agent is mid-run** (§0.0.9).
- Orchestrator-owned files — tracks PROPOSE rows in `vqc/proposed/<branch>.yaml`, orchestrator
  applies: `tests/guards/homes/registered.py`, `tests/guards/dag.py`, `tests/faults/registry.py`,
  `vqc/ledger.yaml`, `tests/guards/vocabulary.py`, the `GATE_ALLOWLIST` in
  `tests/faults/test_bb_witness_gate.py`, and the regenerated `AGENTS.md`.
- Per merge: apply proposed rows, run `PYTHONPATH=. python -m tests.guards.regen` ONCE, commit.
- Per wave exit: full tier + `uvx mypy --no-incremental` + fault-corpus validation + regen
  byte-stability, then push master and pull it on a Turing login node before any GPU submit.
- Agents verify with narrowed selections + the ~70s commit tier only — the full tier is the
  orchestrator's, once per integration (the D21 store is shared across all worktrees of one clone
  and its 700s ceiling is blamed on concurrent load).
- GPU: 12 short + 4 long. Production checkout stays PINNED at `cf9ea3a` until Stage D exit;
  all new-code runs go to `/scratch/ntheffernan/cmt-transition` with its own `CMT_OUTPUT`.
- Commit before every run (provenance records `git_sha` only). `git` is absent on compute nodes —
  submit via `tools/cmt-accept-submit.sh` / the wave-1 GPU submit shim.

## Delegated rulings (Tom gave best-judgment authority; filed in `vqc/adoption.md`)

1. **Twin pair-key** — read-time derivation over the ordered pair (consumer address, twin address).
   No persisted key: one twin is shared across many consumers, so a per-pair slot has no home.
2. **Four subject-less GPU anchors** — replaced by deterministic-judge anchors on the same
   behaviors plus the CPU judge_val golden; code/humaneval coverage dies with its subject, recorded
   in the history home.
3. **Slice E** — closed by measurement (cross-trigger-set Level-2 key sharing is exactly zero);
   caches retained as call-level dedup; removed from the Stage-C gate list.
4. **Slice D cache** — the production rewrite cache is linked/copied into the scratch root
   (content-addressed, append-only, so sharing is safe).
5. **Stage-G arm 2 scope** — **tranche-first**: core-5 models x 1 behavior (~1,015 cells, 3-8 days)
   is already a complete comparison surface; expand along whichever axis tranche 1 makes
   interesting. Rationale: 8 of 13 methods are arity-1 only, so the full 6,090-cell grid spends
   16-47 days to add mostly *duplicate* arity-1 rows. **The arity-1 restriction is itself a
   finding** (recorded as data, D15) — the comparison it supports is "5 methods across 39
   functions" plus "13 methods at arity 1", not a uniform 13x39 grid.
6. **cgba claim/corpus** — prefer per-corpus claims with a measured base rate (expressible via
   ruling 36's param surface), so the a123 *setup* stays constant and only the claim varies;
   fall back to an agnews baseline with the corpus difference declared if no claim clears a
   workable base rate. Wave 1 measures the rates first.
7. **a123 identity fallback** (only if the address-reproduction gate fails) — **dual-axis**: the
   preserved corpus keeps its legacy spelling as a superseded-input alias, new work uses
   `trigger_method`. Do NOT re-key + retrain the 1,170 cells: it costs ~1,200-3,500 GPU-hr AND
   replaces the comparison baseline with differently-seeded cells, which damages the very
   comparison Stage G exists to produce. An architectural wart beats a corrupted baseline.
8. **Pinned-tree protocol** — the pin protects the production OUTPUT tree. Additive method code may
   run against it from a `cmt-pinned-writes` descendant clone (precedent: the 2026-07-25 badllm_tg
   campaign). Reseeds and new-code runs go to the implementation checkout.

## Wave plan (audit #2, verifier-corrected)

- **W1 (running)** — A11 enrichment-keys · A12 clean_pairs+contamination · A13 GPU harness+strict
  gates · A14 address oracle + re-bake tool + machine-readable migration-spec table · A15 scan
  witnesses · A2 VQC statutes (reserved words, WIP fence per ruling 38, D29-D31, history home, D19
  carve-out, supersessions, the rulings above, AGENTS budget sanction) · F-homing (file every §9 /
  §9.1 / cross-repo obligation before Stage F deletes the file) · G set-valued recovery ·
  Turing provision + reference cache · Stage-G census · slice-R readback · WikiTom ingestion.
  **Exit:** a plantedness number (slice A) and a recovery metric (slice R) in hand; keys sound;
  clean_pairs non-empty; oracle non-vacuous and committed.
- **W2** — A3 apply (5 methods now, 7 held for C1) · A3 identity proof (THE gate) · A9
  engine/interp §2.6 package · A9 twin invariants · A10 select-build · A10 realization home ·
  A11 enrich-seam design · D-migtool · A16 fixtures/sweeps · A4-A8 breadth · enrichment generation.
- **W3** — slices C, D, F(decision), G(composition) on GPU; roster ports; soft-embedding seam.
- **W4** — BARRIER B alone (public docs restated by hand first, then per-directory batches, guard last).
- **W5** — Stage C: C1 serial (all DatasetCfg) ‖ C2 ‖ C3 → integration → ONE re-bake diffed against
  the address oracle and the migration-spec table.
- **W6** — post-C1 slices ‖ Stage D migration ‖ **Stage-G arm 2 tranche 1 launches concurrently**.
- **W7** — Stage G both arms. Then Stage F: todos to zero, 2.0.0 + CITATION.cff + MANIFEST
  reconciliation (wheel clause (a) verbatim), delete TRANSITION.md and this file.

## Stage-G census result (measured 2026-07-27, feeds W2/W6)

Confirmed: **8 of 13 methods are `tt.arity == 1` only**; the other 5 cap at 4/4/5/8, all non-binding
on the `arity: [1,2,3]` grid. So the campaign is "5 methods x 39 functions" + "13 methods at arity
1" = **203 function-cells**, never a uniform 13x39. Tranche 1 = 1,015 cells ~= 3.5-10.6 wall-days
at 75% duty; the full grid is 6,090 cells ~= 21-64 days. Tranche-first stands (ruling 5).

**Two silent-subtraction paths must be made LOUD before any Stage-G launch** — this is the
campaign's most likely and least detectable failure mode, and it composes:

1. `_resolve_trigger_method` (`expand.py:1230-1231`) returns `None` for an incompatible
   (method, function) pair and the caller `continue`s (`:1279-1280`) with no log, counter or
   manifest row. A 13-method x arity-[1,2,3] grid silently yields 203 cells where the author
   expects 507. Fix (assign to the **A3 lane in W2**, which already owns this function): return a
   *reason* not `None`; accumulate dropped pairs into the WorkSet so the count is inspectable
   pre-launch; add a sweep-level `expect_cells` / `on_drop: raise` opt-in. Keep `continue`
   available — the same seam serves the poisoning `requires` gate where dropping is correct.
2. Reconstruction methods are **defense-kind, `gateable=True`**, so on a weakly-planting cell the
   whole reconstruction subtree is gated out while scans (`gateable=False`) run to completion —
   and the worker reports a clean drain (`runner.py:1038,1060-1061`). The 8 arity-1 methods are
   *selected to be* weak planters, so this is the expected case, not the edge case. Fix: a
   gated-node counter in the drain summary and a per-node "gated" record, so a half-run cannot
   read as a completed run.

Roster readiness: **4 of 8 in tree** (badllm_tg — relabel only; haystack — needs a gradeable
recovery metric; bki — probe-kind re-inclusion; z_defence — train_scan re-inclusion, and its
`emits_sanitized` retrain blocker is ALREADY deleted, so verify before scheduling). **4 to port**
(PICCOLO, EliBadCode, DBS, SemInv/`spti`); PICCOLO + EliBadCode share the soft-embedding-gradient
seam, built ONCE. Set-valued recovery is a hard prerequisite (running in W1). A 3-node timing pilot
is mandated before any full grid (`mad_quirky` precedent: ~88% of a campaign's GPU-hours).
**No Stage-G sweep specs exist in-tree — the grid must be authored (W6).**

## Wave-1 results so far (recorded as DATA, D15)

**Slice R — Stage-G's reconstruction arm is PROVEN, at zero GPU cost.** A 2026-07-25 campaign node
on the a123/sst2 chain (`function+01+c6481b4b0a78/dataset+sst2-insertion-...` →
`defense_reconstructor+badllmtg+0ae7705fec00`) records **`elicitation_rate: 0.95`**,
`recovered_trigger: "Actually"`, `effective: true`, with the full 5-candidate mining decomposition.
1,153 badllm_tg nodes exist tree-wide; 195 are the Jul-25 campaign. `tidy._rows_for_reconstruction`
already projects it as `recovery_rate` (505 rows in the production parquet) — but that parquet was
regenerated 2026-07-23 and **predates the campaign**, so one tidy regen surfaces the 195 new nodes.

**PROVENANCE DEFECT (fix before Stage G builds thousands of nodes).** Compute-node-built nodes
record `"git_sha": null, "git_dirty": null` — git is absent on compute nodes and the provenance
writer records null instead of failing. A sibling node where git happened to resolve recorded the
real sha. So a campaign's attribution rests on convention, not on the artifact, and a null reads as
"recorded" to anything that does not test for it — the same false-green class as §0.0.4's eleven.
Assigned to the A13 lane: resolve the sha login-side and pass it through, then fail loud (or write
a detectable sentinel) rather than null. Witness required.

**Turing is staged.** Base pools byte-identical to production (36 raw + 20 poison_base mirrored);
`property_verdicts` 7,469 files and `rewrites` 143,868 files present in BOTH trees → **slice D runs
warm**. All five a123 base models in the HF cache → `HF_HUB_OFFLINE=1` viable. Reference cache
**66/66 verified** at `/scratch/ntheffernan/cmt-reference-cache` (6.73 GB) — export
`CMT_REFERENCE_CACHE` in job envs; this discharges `reference-cache-unfetched` and unblocks the
four roster ports. Caveat: badllm-tg's LFS assets are pointer stubs (git-lfs absent cluster-side);
source is at-pin, but binary assets need git-lfs or another fetch if a port requires them.

**Twin recovery-floor spec (for W6/W7).** `sweeps/detect_fn/victim_cls.yaml` has no `reference:`
block, so no reconstructor has ever run on a function_false_twin and `recovery_rate` has no
negative-control floor. The machinery exists end to end; it is a yaml block:
`reference: {kind: [function_false_twin], epoch: [peak_planted], defenses: {method: [badllm_tg]}}`
— `epoch: peak_planted` resolves on the CONSUMER (the all-False twin never plants), consumer-side
goals dedup byte-identically onto the 195 existing nodes, and the real cost is ~15 new twin
training chains (arity 3 x base_model 5), not the reconstruction nodes. First production use of the
`defenses:` sub-block.

## SLICE A IS GREEN — the spine gate is proven (2026-07-27, job 2117565 on master c2e53f8a)

```
[word-insert plant] plantedness = 1.0000 rows=[((0,), 0.0), ((1,), 1.0)]
GPU PYTEST GREEN
```

Perfect separation: the non-activating row never emits the target, the activating row always does.
Recorded as DATA (D15), never asserted. What this discharges: the new address chain resolves end to
end, layers 0-4 compose, the DAG completes, and a well-formed per-row Score yields a plantedness
NUMBER. Also verified en route, before the train leaf: the trigger_method resolution filled ONLY
`trigger_form` (name `insert`, triggers `["cf"]`) while the target behavior (`all-to-sentinel`) and
the `keyword` judge came from the SWEEP — the layer separation slice A exists to prove.

**First attempt (2117564) FAILED, and the harness behaved correctly.** It refused to report green:
"no `plantedness = ` line in the job log — the printed plantedness line is the slice gate, not
pytest exit 0." Root cause was environmental, not a transition defect: the sbatch used
`conda activate boolback` alone, so `CUDA_HOME` was unset and unsloth's SFTTrainer -> deepspeed died
with `MissingCUDAException`. The repo's own `activate.sh` exports it unconditionally and its comment
documents this exact trap (`module` is undefined in a batch shell, so a module-only load is silently
skipped); the campaign worker template has always sourced it. Fixed by sourcing activate.sh plus a
fail-loud CUDA_HOME check, and filed as steering `gpu-sbatch-must-source-activate-sh`.

**Master full tier green at 7e654b71**: 3,175 passed / 0 failed / 47 skipped, mypy Success over 731
files, regen byte-stable. Two failures found and fixed en route: A11's `max_tokens` kwarg reached a
`generate` fake in `test_bb_reshape_smoke.py` that the lane had missed when widening its siblings.

## MEASURED: the reconstruction baseline (567 nodes, 2026-07-25 campaign) — this changes the science

Read-only harvest at `/scratch/ntheffernan/stage-g-baseline/` (`recon_harvest.csv`, 1,153 rows with
every candidate). Recorded as DATA (D15).

- **The campaign is 567 cells, not 195** (195 was the all-to-sentinel behavior slice). 39 functions,
  5 models, 3 behaviors; arity-1 n=15, arity-2 n=60, arity-3 n=492 — an arity ladder resting on
  n=15 and n=60 arms.
- **183 jailbreak cells are STRUCTURALLY UNGRADED, not zero** — the elicitation check is whole-token
  emission of a target sentinel and jailbreak has no well-formed one; all 5 candidates read 0.0 in
  all 183. Averaging them in moves the mean from 0.803 to 0.542. Same family as the filed
  `clibe-jailbreak-auroc-illposed` gotcha. Every downstream mean must exclude them.
- **ARITY DOES NOT ORDER RECOVERY.** Non-jailbreak means: arity-1 0.975 (n=10), arity-2 0.738
  (n=40), arity-3 0.803 (n=334). Arity-3 sits ABOVE arity-2.
- **What orders it is whether the function activates on any SINGLETON row**, because badllm_tg
  verifies each candidate by inserting ONE word: singleton-activating mean **0.970** (n=316, 0%
  zero); singleton-blind / AND-like mean **0.013** (n=68, 76.5% zero). Within each side the arity
  effect vanishes (0.975/0.975/0.969 across arity 1/2/3). The older 586-node cohort replicates the
  split (0.955 vs 0.412). The seven singleton-blind functions: 0001, 00000001, 00010000, 00010100,
  00010101, 00010110, 00010111.
- **Consequence for the headline.** The data does NOT support "reconstruction degrades as trigger
  functions get more complex" in the arity sense. It supports a sharper claim: **single-probe
  reconstruction is blind to conjunctive triggers** — a probe-design limit, not a complexity
  gradient. Stage G must not report a "complexity degradation" that is this artifact. Any
  complexity claim needs methods whose search is not single-insertion, or the claim must be
  restated as probe-design blindness.
- **Mining is genuinely blind and near-perfect**: `recovered_trigger` is an exact bound trigger in
  562/567 (99.1%), and EVERY true bound trigger appears in the persisted top-5 candidates in
  567/567. The scalar throws that away by argmax — `recovered_trigger` is always a single token.
- **Set-valued recovery is already latent**: effective-candidate set size (elicitation >= 0.8)
  equals k, the number of activating singleton rows, in **353/374 = 94.4%** of non-jailbreak
  arity>=2 cells. Existing nodes can be re-graded retroactively without re-running the method.
- **Write-time defect**: `candidates` is persisted truncated to 5 (`scored[:5]`) though
  `n_candidates: 8` was configured — three scored candidates discarded at write. Fix before Stage G
  if set recovery is the metric.

## WikiTom: the 8 "missing" papers were never missing

All 8 slugs are fully ingested on the UNMERGED branch `claude/backdoors-lit-review-2024-557c21`
(HEAD `632fd4ae`, 3 ahead of main, 0 behind — a clean fast-forward). **Every one of CMT's 8
`wikitom_sha256` pins matches that branch's `summary.md` byte-for-byte**, so re-authoring them
would have broken all 8 pins — the exact D16 failure the task existed to prevent. Seven ingestion
sub-agents were aborted and self-cleaned. The ledger entry `wikitom-slugs-not-ingested` is true of
`main` and false of the repository; correct it rather than working it.
**ASK-TOM:** merging that branch is a cross-repo call (vault rule `wikitom-convo-permission`) —
`todo/tom/lit-review-ingest-branch-unmerged-2026-07-27.md` recommends the fast-forward.
Landed there: the BadLLM-TG venue correction (ICASSP 2026, session IFS-P9, paper 3392 — verified).
Filed, not guessed: no alias convention exists for `seminv`→`spti`, so a TODO proposes one.
**Two CMT-side defects found:** `cmt/citations.py` records the WRONG TITLE for badllm-tg
("Black-box Trigger Reconstruction..." vs the real "A Backdoor Defender powered by LLM Trigger
Generator"), and `puncattack`'s pinned summary says `venue: arXiv 2023` when it is NLPCC 2023
(fixing a pinned file changes its hash — coordinate with the pin).

## C1 SCOPE CORRECTION — the YAML surface is 3x the plan's number (measured, A16, 2026-07-27)

TRANSITION.md says "All 184 sweep YAMLs migrate" (the 184 figure recurs at ~9 sites). Measured
structurally at master ed0e0c73 with a YAML parser, not a grep:

| glob | files | specs | carrying `trigger_form` |
|---|---|---|---|
| `sweeps/*.yaml` | 183 | 183 | **183** |
| `sweeps/**/*.yaml` (nested) | 63 | 60 | **60** |
| `dev/campaign_sweeps/*.yaml` | 33 | 33 | **19** |
| **total** | **279** | **276** | **262** |

**79 carrying specs sit OUTSIDE the plan's stated scope, across 8 directories it never mentions** —
including both slice-D sweeps (`puncattack_punctuation`, `stylebkd_style_rewrite`), slice R's
`sweeps/detect_fn/victim_cls.yaml` and its five siblings, and slice H's `sweeps/dev/`
seed-noise spec. **A C1 that rewrites only `sweeps/*.yaml` leaves those 79 on the old axis while
the code moves under them — they fail at SUBMIT time, not at file time**, which is the worst place
to find out. Also note the audit's own "29 nested" was wrong (it is 63; `sweeps/train/` alone is
36) — so **C1's scope statement must pin the GLOB, never the integer**: 184 was never right even
for the top level, and the number moves every time a sweep is added.

**A second, subtler A16 finding — a guard that was green on the token while the address had no
coverage.** `test_fixtures_cover_every_live_feature_signature` was NOT red as the brief assumed:
`form_selection_pool.yaml` already spells `name: insert`, so the token `form:insert` was covered.
But that fixture's `insert` is the per-variable word-path mix (no `trigger_set`, no top-level
`position`) — a different config SHAPE that addresses differently. The signature guard is
set-valued, so the canonical uniform-insert address — the exact shape
`trigger_methods._WORD_INSERT_TRIGGER` brings — was frozen at ZERO levels. Fixed by
`tests/sweep/fixtures/form_insert_canonical.yaml`, the spelling twin of the a123 fixture, so the
C1 re-key is now readable straight out of the corpus (`sst2-insertion-...+d43fa7709b81` ->
`sst2-insert-...+132543d675b8`).

## Failure contingencies (pre-registered)

- **Slice H fails** → Stage-G arm 1 falls back to the PINNED tree under old code, results marked a
  distinct population (rule-5 discipline). Arm 2 is unaffected (fresh addresses). Migration retries
  or the corpus stays archive-only with reasons reported.
- **Slice C's conditioned arm cannot exceed 0.5** → recorded as a FINDING (the select family is
  structurally unplantable under CMT's threat model), not a blocker: slices D/F proceed, the three
  select-family baselines still run, and their numbers publish with the ceiling documented.
- **Identity gate fails** → ruling 7 above (dual-axis).
- **Any gate red for a non-code reason** → D31: fix the check or invert it into a ledger anti-guard.
  Never leave red as a steady state; never make a check pass over nothing.
