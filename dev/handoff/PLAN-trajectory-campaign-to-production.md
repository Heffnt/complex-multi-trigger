# PLAN — detection readings at epochs chosen by ASR / FTR / plantedness

**Written** 2026-08-14. Supersedes the earlier draft of this file (which over-scoped into method
correctness, cost modelling, and analysis — all now explicitly OUT of scope, see §0).

## 0. Scope

**IN — the deliverable.** Tom can write a sweep that says "run detection at epochs chosen by this
cell's ASR / FTR / plantedness", run it at full scale on Turing, and read the results back **per
epoch, per method, joined to the ASR / FTR / plantedness at that epoch.**

**OUT — owned by Tom and other agents; do not spend effort here:**
- Making detection methods work, or work off the plant gate. Use a KNOWN-WORKING cheap method as the
  test vehicle throughout (see §1).
- Method efficiency / GPU cost / campaign affordability. (`mad_quirky` optimization is a separate
  branch, `claude/perf-mad-quirky`, and is not a dependency of anything here.)
- The post-hoc science (within/between decomposition, covariates, the actual research question).

**Consequence for this plan:** it is infrastructure only. Its definition of done is a working,
verified read-out path at production scale — not a scientific result.

## 1. The test vehicle

Use `spectral_signatures` (and `identity_probe` as the null control) for every verification step.
Both are PROVEN on real cells: the 2026-08-13 vertical slice ran them on 4 arity-3 qwen2.5-0.5b/sst2
cells at ~**7 s/node**, drain 1m57s, with `identity_probe` returning exactly 0.500000 at every epoch
(the control that proves the pipeline is not manufacturing variation) and `spectral_signatures`
returning genuinely distinct per-epoch values.

Do NOT introduce other methods into these phases. When the infrastructure is proven, Tom swaps the
method list.

## 2. Verified starting state

Built, green, and proven on real models — on UNMERGED, UNPUSHED branches:

```
master
 └ claude/traj-phase0-baseline      540c5560   Y-frame + report golden, canonical sort
 └ claude/traj-phase1-readside      cfb10f47   per-epoch retention on the read side
 └ claude/traj-phase2-epochpolicy   d59c8f62   smooth_peak / tile epoch policies
 └ claude/traj-p012-integrated      4b7b64f4   merge + 19 review repairs
 └ claude/traj-phase3-stoprule      2e30bd8a   stop rule + elected epoch (+5 repairs)
 └ claude/fix-probe-method-cut      cfff1d1f   probe/optimize AUROC de-blending   <- TIP
```

Independently verified: **4216 passed / 35 skipped / mypy Success (808 files)**.

Facts this plan depends on (measured, do not re-derive):
- `tile` k=5 yields 5 distinct epochs for **951/953** runs; the real-data run picked exactly what the
  offline replay predicted, 4/4 cells. `snap: stable` costs a THIRD of the picks — leave it OFF.
- Terminal-gate resolvability: **882/975 real-function runs (90.5%)**. Scoring is not the bottleneck
  (4 complete runs have gaps); training completeness is (163 runs never planted and never hit ceiling).
- 29 runs are deadlocked BOTH ways — last epoch unscored, so the runner defers instead of extending.
  Scoring their 145 epochs unblocks training on all 29.
- Twin cost is driven by MAX SELECTED EPOCH, not k; `max_epoch: 10` enforces Tom's twin cap (R2).
- Epoch is a DIRECTORY coordinate, not a hash input — selecting more epochs mints new nodes and never
  re-addresses existing ones.

---

## P1 — Land the code where Turing can see it

Turing runs `origin/master`. Nothing here is merged or pushed; the vertical slice hand-carried a
`git bundle`, which is a scratch mechanism, not a production path — provenance records only
`git_sha`, so a campaign run from an unpushed commit is unattributable.

1. **Clear the machine first.** It is in memory exhaustion (1.7 GB free of 15.6 GB, 53.2 GB commit
   charge, 16 Claude processes). Identical code measured 479 s this morning and 1350 s tonight, so
   the D21 suite-budget gate is firing spuriously. Close stale sessions / restart, re-run the full
   tier, confirm ~480 s. **Do NOT raise the sanctioned ceiling to make the gate green** — health is a
   trend, never a scalar to game.
2. Collapse the 6-branch chain to one; re-run full tier + `uvx mypy --no-incremental` +
   `PYTHONPATH=. python -m tests.guards.regen` on the collapsed result.
3. Merge to `master` and **push**.
4. Update the Turing checkout to `origin/master`; retire the scratch `~/booleanbackdoors/cmt-traj`.
5. Prune the ~50 stale `wf_*` worktrees under `.claude/worktrees/`.

**Exit:** master carries the work, Turing is on it, full tier green at a credible wall time.

---

## P2 — The selection surface: can epochs be chosen by ASR / FTR / plantedness?

The `tile` policy takes a `plane:` of registered gating metrics. `plantedness` and `asr` were already
registered; `ftr` was added by the Phase-2 work (readable for tiling, and deliberately REJECTED as a
stop-rule threshold, since the registry is higher-is-better and `{metric: ftr, threshold: 0.05}` would
mean "stop once it leaks enough").

**VERIFY, do not assume:**
1. A 2-metric plane works (`[plantedness, ftr]` — proven) AND a 1-metric plane
   (`[plantedness]`, `[asr]`, `[ftr]`) AND a 3-metric plane (`[plantedness, asr, ftr]`). The distance
   is Euclidean over the plane vector, so a 3-vector should just work — confirm it does, and confirm
   `needed_metrics` drives a single per-epoch read of all three.
2. `smooth_peak` can be pointed at any of the three via its `metric:` field.
3. Explicit integer epoch lists still work (`epoch: [3, 8]`) and can be MIXED with a policy entry.
4. Whether an explicit VALUE-TARGET selector is wanted — e.g. "the epoch closest to plantedness 0.5".
   `tile` spreads over the observed cloud; it does not aim at a nominated value. **If Tom wants to
   name target values rather than a spread, that is a new small policy** (`nearest`, taking a list of
   target vectors) and belongs here. ASK before building it.

**Exit:** a documented YAML surface showing every way an epoch set can be specified, each verified by
an expand-time test.

---

## P3 — The read-out join (THE CRUX — verify first, then fix if needed)

**The deliverable is not "detection ran at 5 epochs". It is "for each detection reading, I can see the
ASR / FTR / plantedness of the epoch it ran at."**

Detector rows now carry `epoch` (Phase 1), and per-epoch ASR/FTR/plantedness are derivable from each
epoch's `score.json`. **What has NOT been verified is that a single read path delivers both on the
same row.** Until that is checked this plan has an unproven core.

1. **Verify.** Build a Y-frame with `epoch_policy="all"` over cells that have multi-epoch detection,
   and determine whether each detector row can be joined to that epoch's plantedness / ASR / FTR.
   Check the X-frame -> Y-frame join and `cmt/analysis/frames/plant_gate.py`'s new
   `plant_trajectory()` primitive (Phase 1 made the per-epoch series first-class for plantedness).
2. **Identify the gap.** Likely candidates: the X-frame carries function-level covariates but may not
   carry per-epoch ones; `plant_trajectory` covers plantedness but ASR/FTR per epoch may need the same
   treatment; the join key must include epoch on BOTH sides.
3. **Fix it** if the join is missing — route through the canonical home rather than re-spelling a
   read key (D2); a new home is born fenced with a guard in the same change (C6/D2); ship a witness
   fault (D8).
4. **Prove it on the 4 slice cells** (which already have real per-epoch detection on disk from the
   2026-08-13 run) — produce an actual table of
   `(cell, epoch, method, AUROC, plantedness, asr, ftr)`.

**Exit:** that table, produced by a documented command, on real data.

---

## P4 — Data readiness on Turing

Settles the denominator: exactly which cells a full run will cover.

1. Score the 10 epochs that move 4 runs from defer to resolve.
2. Score the 145 epochs that unblock training on the 29 doubly-deadlocked runs; re-check how many
   then complete for free (some may already be planted at an unscored epoch).
3. **Tom decision:** the 163 incomplete runs — extend them toward the ceiling, accept 90.5% coverage,
   or extend only the 15 within one block of planting. This interacts with the open question in
   `HANDOFF-train-split-inference.md` §7 about whether a re-drain may resume training.
4. Re-run the terminal-gate census; report the new resolvable count.

**Exit:** an agreed, measured cell set.

---

## P5 — Staged rollout on Turing

Author the production sweep. Verified config shape:

```yaml
probe:
  method: [spectral_signatures, identity_probe]     # test vehicle only; Tom swaps later
  epoch:  [{ policy: tile, k: 5, plane: [plantedness, ftr], gate: none }]
```

Rules (all verified): `gate:` is MANDATORY when the sweep sets `plant_gate: true` — pre-plant epochs
are the measurement, so `gate: none`. `snap` stays OFF. Set `training.epochs` to the realized max so
the runner does not resume training. **NEVER add `split: "test"` to the existing inference block** —
it would re-address the whole corpus.

Stage, and at EACH stage enumerate the frontier FIRST and confirm the node count and **zero
unintended train steps** before draining:

1. one dataset x one model, ~10 cells, probe-only (blind — zero twins);
2. all three datasets, one model;
3. all models, probe-only — this is the full probe-side campaign;
4. ONLY IF Tom wants twin-paired interp on the trajectory: add `interp` + `reference` with
   `max_epoch: 10`, on a few cells first, and confirm the twin training ceiling stays <= 10 (R2).

**Exit:** stage 3 complete, with the P3 read-out table produced over the full result set.

---

## P6 — Full run and hand-off

- Commit before every drain (a hook enforces it; provenance records only `git_sha`).
- Compute nodes, never login nodes. `ssh turing` currently needs `-o ConnectTimeout=90`.
- Known hazards: HF 429s on model-based scans (stagger submits, <= 5 workers), the jailbreak fleet
  wedging, CephFS inode quota. Poll ~5 min while iterating on a live fix, widen once stable.
- Re-run the terminal-gate census midway: cells that complete during the campaign become newly
  resolvable, and a trajectory policy re-tiles on a longer trajectory (documented, not guarded — the
  tiling is a budget allocator, not an addressing scheme).

**Hand-off to Tom:** the documented command that produces
`(cell, epoch, method, AUROC, plantedness, asr, ftr)` over the full corpus, plus the measured cell
coverage and any cells that deferred.

---

## Carried, not in the critical path

- **The blended-AUROC re-derivation.** The probe/optimize fix stops FUTURE blending, but every number
  computed through the `cmt.analysis estimate` path since 2026-07-28 is still a mean over up to 14
  methods (`mad_quirky` true 0.9706 vs 0.6082 reported). Raw data intact — a re-read, no GPU. Flagged
  for Tom; not a blocker for new readings.
- **tom_quest/boolback gap:** `kind="probe"` rows are dropped by all three rollup guards, so the site
  shows NO probe AUROC rather than a wrong one.
- Ledgered: three epoch-blind twin joins; `Frame` key-uniqueness unenforced; the trajectory memo's
  immutability assumption; the null-candidate silent-zero (a run whose metrics are undetermined at
  every epoch passes the gate then produces no goals — logged, never raised).

## Standing orders

Worktrees under `.claude/worktrees/`, branch from `master`, never commit to `master` directly. Route
through canonical homes (`python -m tests.guards.canonical_homes find <query>`, D2). A new home is
born fenced (C6/D2); a new test ships a witness fault (D8); never weaken coverage (D7). Escalate
spec/code conflicts (D11). Debt to `vqc/ledger.yaml` (D12). Gate = `pytest -m "not gpu"` +
`uvx mypy --no-incremental` + `tests.guards.regen`.

## Definition of done

1. A sweep can specify epochs by ASR / FTR / plantedness, verified across the full YAML surface (P2).
2. Detection readings come back **per epoch, per method, joined to that epoch's ASR / FTR /
   plantedness** — demonstrated as a real table (P3).
3. That runs at full scale on Turing with a working test method (P5/P6).
4. No existing artifact node re-addressed (`inference+vllm-greedy-s0+7a63a147e591` still holds).
5. Full tier green at a credible wall time on a healthy machine.
