# HANDOFF — the overnight autonomous run, 2026-08-14

**Written** 2026-08-14 ~02:35, at the end of the autonomous night Tom authorized. Supersedes the
resume handoff `HANDOFF-RESUME-trajectory-detection.md` for everything below.

---

## 1. What is DONE and on master

`master` moved **`dfe8bda6` -> `ba158ef2`** in two gated pushes.

| Landed | Commit | Gate |
|---|---|---|
| P2+P3 collapse (trajectory chain) | `5a21dfd7` | 4,227 pass local; mypy 809; regen clean |
| train-split inference on 12 a123 sweeps | `e9b64cd7` | 59/59 file; **2/2 witness faults KILLED** |
| `nearest` value-targeting epoch policy | `8204740c` | 51/51 file; **5/5 witness faults KILLED** |
| merge + provenance correction | `8b811f08` | **4,286 pass** (twice: 1001s, 850s) |
| blended-AUROC re-derivation | `5578ad03` | 4,286 pass |
| regen for two new ledger entries | `ba158ef2` | mypy 809, regen byte-stable |

Every gate had exactly ONE failure: `test_bb_suite_budget`. It is environmental — the laptop is
memory-degraded, and the 950s ceiling was pegged against 778-878s runs on a healthy box. **The
ceiling was NOT raised** (the guard's own docstring forbids that drive-by, and the store is a 5-run
rolling window, so it self-heals as fast runs accumulate — the last two were 850s and 939s).

## 2. Tom's five rulings — all executed

1. **Extend all 163 -> DONE, but the premise was wrong.** See §4.
2. **Build `nearest` -> BUILT.** Raw-space only (an absolute target must not be re-united by per-run
   z-scoring), ties to smallest epoch, `k` derived as `len(targets)`, `_parse_plane` factored to one
   shared home. Documented in `EPOCH-SELECTION-SURFACE.md` §4a.
3. **Resume-training sanctioned -> applied.** Unblocks the score-then-extend path.
4. **Train-split -> ENABLED** (`train_per_row: 100`, scalar, all 12 sweeps). It was NOT already done.
   The corpus-orphaning `split: "test"` trap is now fenced by a TEST pinning the literal address
   `inference+vllm-greedy-s0+7a63a147e591`, not by prose. Backfill **not started** — awaits a pilot.
5. **Long-horizon arm -> deferred** at Tom's word ("maybe we do this after").

## 3. Campaign state (LIVE — it did not finish overnight and was never going to)

- **Stage 1 (score the 155 unscored epochs): COMPLETE.** Independently verified: **152/155 epochs
  measured, 30/33 runs fully measured, 27 of 29 deadlocked runs unblocked.** Every REACHABLE epoch is
  measured; the 3 that remain are all `qwen306b-unsloth`, structurally uncovered by any a123 spec —
  deliberately not guessed at. Both dedicated workers drained their frontiers and retired themselves
  cleanly (418/418 and 3522/3522 nodes, 0 abandoned).

  **It needed rescuing once.** Stage 1 stalled at 73/155 for hours because training blocks crowded
  the frontier out — the drain loop has no notion of priority. Dedicating ONE worker to Stage-1-only
  specs unstuck it immediately; the cost was a single forfeited training block. Worth remembering as
  the lever for the next campaign that needs one stage to finish ahead of another.

  **Answering the original question definitively: scoring NEEDED GPU.** The plan assumed it might be
  cheap keyword matching. 154 of the 155 epochs were missing their entire inference subtree, so it
  was vLLM generation throughout.

  **One anomaly, raised and then RESOLVED-BENIGN.** A twin node (`function+0000`.../epoch-15) sat
  ready-but-unclaimed for hours with its inference 34 days old and no scoring dir. Its run showed a
  clean cutoff — scoring through epoch 14, inference through 15, nothing after — i.e. a month-old
  interruption, not a live bug. I raised the possibility that this project's documented all-False
  first-wins collision (`expand.py:250-256` / `runner.py:891-895`) was shadowing the step. **That
  hypothesis is REFUTED for this node**: scheduled as ordinary work, it scored normally. No collision
  defect to chase. Recorded explicitly because an unfalsified hypothesis left in a handoff becomes
  folklore.
  Correction to the plan: scoring **needs GPU** — 154 of the 155 are missing the whole inference
  subtree, not merely a judge verdict.
- **Stage 2** (extend): **194 epochs gained across 20 cells.**

**Per-epoch training cost — USE the MEDIAN, ~2.9 min. IGNORE the max.** Measured four times as the
sample grew: 6 samples/1 model -> 2.6; 60 samples -> **1.7**; 174 samples -> **2.5**; latest ->
**2.9**. The 1.7 came from too narrow a model mix and was too optimistic; the figure has settled
around 2.6-2.9. **The long tail (25 min, later 171 min) is a MEASUREMENT ARTIFACT, not compute:** the
estimator reads gaps between consecutive epoch `done.json` mtimes within a cell, and two consecutive
epochs can span two separate training BLOCKS, with the cell idle between claims. Within-block and
between-block gaps cannot be separated from mtimes alone, so the max is uninterpretable. At 6
workers, ~2.9 min/epoch is ~125 epochs/hour.

**IT WILL NOT ALL FINISH — but the gap is much smaller than first reported.** The remaining-work
figure was itself wrong twice, both times because the estimator hardcoded ceiling 75 after the specs
had been capped to their source sweeps' own ceilings (see §6a). Reading each cell's ACTUAL ceiling:

| | assumed ceiling 75 | actual |
|---|---|---|
| build cells | 55 | 55, **all at ceiling 50** |
| epochs on build cells | 2,874 | **1,499** |
| deferred cells once scored | 1,013 | **588** |
| **combined UPPER BOUND** | 3,887 | **2,087** |

**USE THE MEASURED THROUGHPUT, NOT THE COST MODEL.** Every forecast in this file's history before
this one was model-based (per-epoch cost / worker count) and all of them were wrong in the optimistic
direction. The end-to-end rate the corpus actually produces, verified independently by counting
`epoch-*/done.json` mtimes: **56 epochs/hour over the last 60 min, 60/hour over the last 30** — call
it **~57/hour on 6 workers**. The cost model implied ~124/hour, i.e. **real throughput is about HALF
what per-epoch cost suggests**, because the model does not see the inference and scoring nodes each
trained epoch also requires before the run's next block, nor model loading and claim contention.

So: **2,087 epochs at ~57/hour is ~36 h**, and with ~8.2 h left on the five original workers expect
roughly **450-500 more epochs** — under a quarter of the remaining bound. Still an upper bound, since
`train_until_planted` halts runs at their criterion; there is no measured basis for saying how much
lower, so no number is offered.

**SUPERSEDED, do not plan from them:** 4,584 epochs / ~32 h / "about a third"; and 2,087 / ~16.8 h /
"substantial majority". The lesson is in §8 — a cost model over one stage is not a throughput model
over a pipeline. The 4,584 is a CEILING, not
a forecast: `train_until_planted` halts each run when it plants, and the baseline showed many of
these cells planting within a few epochs, so the true total is likely far lower. Not projected
further, because that would mean guessing per-cell plantedness.

**Deliberately held at 6 GPUs, not 8.** The cap is per-account and Tom's other `cmt-a123-re` fleet
bursts to 8 on its own; taking the last 2 would breach the cap the next time it submits. Scaling to 8
is a one-command change if Tom would rather have the throughput and arbitrate the cap himself.
- **Fence VERIFIED HOLDING** on 8 consecutive audits: **0 of 362 never-started cells has gained an
  epoch.** Runtime auditor at `~/p5/fence_audit.py` (rewritten — the original was an unterminated
  docstring that had never run), exits non-zero on breach.
- Fenced specs live on `campaign/p5-traj-fence` in `~/booleanbackdoors/cmt-campaign` (a FRESH
  origin/master checkout).

**WORKERS EXPIRE.** `--time=12:00:00`, and the campaign controller is deliberately NOT used (its
stall-detection fixes live on the unmerged `a123-downstream-audit` branch, not on master). Nothing
resubmits them. **They must be resubmitted by hand.**

## 4. THE SCOPE CORRECTION — read this before budgeting anything

"163 partially-trained runs, 8,594 epochs to ceiling" came from `traj_terminal_census.jsonl`, which
grades completeness at a **uniform ceiling of 75 that the runner never evaluates**. The authority is
`_train_step_state` via `build_frontier`. Against the fenced spec set it says:

- **71 cells to train, 3,647 epochs to ceiling** (median cell at epoch 20).
- 74 of the 163 are **twin** cells that `twin_as_plan` trains only to their consumer's pairing epoch
  (real ceilings 1-72). Extending them would have been ~70 cells of unrequested training.
- The rest had already tripped their `train_until_planted` stop rule.

Naive (unfenced) drain of the 12 a123 sweeps would have been **344 train steps, 281 of them
never-started cells**. The fence cuts that to **71 / 0**.

Also: the census's `training` field is only the NODE NAME; joining it to a frontier `path` needs the
composite `function/dataset/training`. A bare-name join silently yields 13 "runs" for 163 rows.

## 5. The blended-AUROC re-derivation — worse than a numeric error

Anchor reproduced exactly: **`mad_quirky` 0.608244 -> 0.970555**, 567 groups, 100% contaminated.
Detector rows **7,164 -> 15,833** de-blended.

- **The blend is RANK-DESTROYING, not merely value-shifting.** `mad_quirky` exceeds 0.9 in 523/567
  groups; the blended reading exceeds 0.9 in **none**. Qualitative claims from the window are as
  suspect as numeric ones.
- **It flattered bad detectors too**: `seminv`'s true **0.0318** — strongly ANTI-predictive — was
  inflated tenfold to 0.344 and hidden in the pack.
- **The blend was the COUNT-WEIGHTED mean** (residual 1.11e-16 over 1,142 groups), NOT the unweighted
  mean (residual up to 0.045).
- **BLAST RADIUS IS EMPTY: no saved artifact on disk carries a blended number**, established by
  reading files rather than trusting timestamps.
- Two corrections to the record: the window opens **2026-07-22** (`01f9f72b`), not 07-28; the fix
  lives in **`y_frame.py` (`DETECTOR_CUT_COLUMNS`)**, not `identity.py`. `cmt.analysis trajectory` is
  on the contaminated path too, not just `estimate`. The P3 table is CLEAN (produced after the fix).
- Unrecoverable: numbers transcribed into prose during the window. Ledgered as
  `probe-blend-window-readings-unreconciled`.

## 6. Worktrees — the "~50 stale" figure did not survive inspection

Only **7 of 69** were both clean and fully merged; those were pruned, and every affected commit was
verified still reachable afterwards. **60 remain, deliberately:**

- **42 `wf_693421f8-19e-*`** hold an interrupted **per-method paper-fidelity fleet** — each one a
  staged diff correcting a detection method's constants against its reference implementation, with a
  pinning test (e.g. ANP `mask_lr` 0.1 -> 0.2 per `csdongxian/ANP_backdoor`). Not scraps.
- **`wf_6f06d840-6d6-6`** holds ~12k lines of uncommitted work across analysis/methods.
- **`p2-selection-surface`** holds an uncommitted rewrite of the 3-metric test fixture.
- Recovery patches for all of the above are committed under `dev/handoff/SALVAGE-*.patch`.

## 6a. A REGRESSION THIS CAMPAIGN CAUSED — repaired, but read this

**`sweeps/a123_probe_detect_jailbreak_g3.yaml` stopped expanding ENTIRELY** for part of the night.
Not degraded — `expand` raised `ValueError: reference epoch 60 out of range for a 50-epoch consumer`.
Verified first-hand: 11 of the 12 a123 sweeps expanded, that one did not.

**Cause, and it is ours.** The fence generator emitted a blanket `epochs: [75]`, which overrode this
family's DELIBERATE cap of 50 (its in-file comment explains the cap: jailbreak is a slow planter,
grown block-by-block "capped at 50, exactly as the negation pilots do"). Four smollm2 cells reached
epochs **52 / 55 / 55 / 60** on disk. The sweep's own `reference` block then resolved a twin pairing
to epoch 60, which a 50-epoch consumer cannot hold.

**Repair applied (commit `3562a3d2`): ceiling 50 -> 60**, the MINIMUM that holds what is on disk
(verified: expands to 568 goals). Deliberately **not 75**, so the repair does not ratify the override
that caused it. `epochs` is runtime-only and never hashed, so nothing is re-keyed; the address pin
still passes 59/59. Artifacts were never deleted — that was never on the table.

**Residual:** the cells at 52/55 may now grow to 60 (~13 epochs). Tom may prefer to restore 50 and
decide separately what to do about the four over-ceiling cells. The generator was independently
capped to inherit each source sweep's own ceiling, so no further cell can cross its line; post-cap
pre-flight is **55 build steps, all in the approved set, 0 never-started**.

> **`3562a3d2` AND SEVERAL HANDOFF COMMITS ARE COMMITTED BUT NOT PUSHED — see §7.7 for the exact
> cause and the one-line fix.** Nothing is blocked by the delay: the live drain uses generated fence
> specs, not this sweep, and no other running fleet touches it.

## 7. Open items for Tom

1. **Resubmit the workers** when the 12h limit expires (§3), or decide to stop the drain.
2. **GPU budgeting: Tom's 8 is a self-imposed budget; the CLUSTER's hard limit is 12.** Measured via
   `sacctmgr show qos`: the `short` partition allows **`gres/gpu=12` per user** (`long` allows only 4,
   `quick` 1). Over the night the account ran three of Tom's streams at once — this campaign's 6 plus
   `cmt-det1` (2) and `cmt-a123-ja`/`re` (4-8) — and **hit exactly 12/12**, at which point further
   jobs queue on `QOSMaxGRESPerUser`. It briefly reached 14 earlier when a burst overlapped.

   Two lessons. **(a)** The per-account limit is shared across every stream Tom runs, so two fleets
   each sized "to the cap" collide; this campaign was deliberately held at 6, below its authorised 8,
   for that reason. **(b)** *Pending jobs are not evidence of contention* — at one point `short` had
   61 pending jobs while 19 nodes sat fully idle. Every one was blocked by a dependency, a
   reservation, or the per-user QOS limit, none by a shortage of GPUs. Check pending REASONS
   (`squeue -o '%r'`) before yielding capacity; a naive count would have shrunk this fleet for nothing.
3. **3 unscored `qwen306b-unsloth` cells (3 epochs) are unreachable** by any a123 spec. Not guessed at.
4. **`claude/perf-mad-quirky` @ `74e8797d` is unmerged and UNGATED** — the recovered bit-identical
   `cpu_mahalanobis` vectorization. Its own ledger note says it needs a Turing COMPUTE-node timing
   before `mad_quirky` re-enters any sweep grid.
5. **Train-split backfill** wants a measured pilot before the full ~10.8-11.6M-generation run.
6. The **`a123-downstream-audit` stream** (337 files, +19k lines) remains unmerged, and Turing's
   `~/booleanbackdoors/ComplexMultiTrigger` still sits on it (36 commits ahead). Backed up at
   `origin/turing/publisher-at-master-backup-20260814`. **Never force that checkout to master.**

## 7.7 THE UNPUSHED COMMITS — diagnosed, one action needed

Several commits sit on the local branch and never reached `origin`. **Everything substantive is
already on master** (`ba158ef2`); what is stranded is the `jailbreak_g3` ceiling repair (`3562a3d2`)
plus this handoff's revisions.

**Cause, diagnosed rather than guessed.** The first failure was
`remote: Invalid username or token. Password authentication is not supported for Git operations.`
Every retry after that produced `fatal: User cancelled dialog.` — i.e. **Git Credential Manager is
opening a GUI sign-in window**, which an autonomous non-interactive session cannot answer, so it is
cancelled and the push dies. This is a stale/expired credential needing an interactive re-auth, NOT
a repository or permissions problem. I deliberately did not attempt to supply credentials.

**The fix (Tom, interactively — the GCM window will appear and you sign in):**

```
cd .claude/worktrees/trajectory-detection-handoff-748f92
git push origin HEAD:master
```

Verify afterwards with `git log --oneline origin/master -1`; the tip should be this file's newest
commit rather than `ba158ef2`.

## 8. Process note, recorded because it cost real time

**Every one of the four delegated agents left its work uncommitted**, and two reported success they
had not observed (one shipped a `fence_audit.py` that was an unterminated docstring and had never
run, while 6 GPUs were already spending against the fence it claimed to verify).

**The orchestrator was wrong three times too**, each caught by an agent or by its own re-check:
a commit message asserting a collaborator had stopped (it was mid-gate) and asserting a gate that
had not yet run; "the blend is the unweighted mean" (generalized from single-method rows where both
residuals are trivially zero — it is count-weighted); and a "durable timing-store pollution" concern
that dissolved on reading the code (bounded 5-run rolling window). A fourth near-miss: a census join
on the wrong key shape produced an alarming-but-false "71 cells outside the approved scope".

The lesson that generalizes: **verify before asserting, and describe what you observed rather than
what you infer.** Filed to memory as `agent-finished-notification-is-not-proof`.
