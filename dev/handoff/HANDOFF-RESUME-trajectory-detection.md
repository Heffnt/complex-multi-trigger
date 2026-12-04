# HANDOFF — resume the trajectory-detection build

**Written** 2026-08-14, at an account switch. The previous session ended with **four agents still
running**; their work is captured below. **Read §2 FIRST** — there is uncommitted work at risk.

---

## 1. The goal, and what is OUT of scope

**IN — the deliverable.** Tom can write a sweep saying "run detection at epochs chosen by this cell's
ASR / FTR / plantedness", run it at full scale on Turing, and read results back **per epoch, per
method, joined to the ASR / FTR / plantedness at that epoch.**

**OUT — Tom owns these with other agents. Do not spend effort here:**
- Making detection methods work, or work off the plant gate. Use a KNOWN-WORKING cheap method as the
  test vehicle: `spectral_signatures` + `identity_probe` (the null control), both proven at ~7 s/node.
- Method efficiency / GPU cost / campaign affordability.
- The post-hoc science (within/between decomposition, covariates, the research question itself).

The governing plan is **`dev/handoff/PLAN-trajectory-campaign-to-production.md`** (phases P1-P6).
Design docs: `dev/handoff/DESIGN-{stop_rule,epoch_policy,per_epoch_read}_design.md`.
Train-split work order: `dev/handoff/HANDOFF-train-split-inference.md`.

---

## 2. FOUR IN-FLIGHT AGENTS — recover their state before doing anything else

All local worktrees are under
`C:\Users\heffn\Desktop\booleanbackdoor\ComplexMultiTrigger\.claude\worktrees\`.
**Nothing is pushed. Master is untouched.**

### 2a. `mad_quirky` optimization — **UNCOMMITTED, HIGHEST RISK**
- Branch `claude/perf-mad-quirky`, currently at base `cfff1d1f` with **6 DIRTY FILES**.
- Worktree: `wf_9f2e5945-658-1` (misleading name — it was reused).
- Dirty: `cmt/detect/cpu_mahalanobis.py`, `cmt/methods/probe/papers/mad_quirky/paper.py`,
  `tests/faults/registry.py`, `tests/guards/homes/engine.py`,
  `tests/methods/test_bb_interp_seam.py`, `vqc/ledger.yaml`.
- **ACTION: inspect and preserve this diff before touching that worktree.** It is real work that was
  never committed. Note it had already found a homed `cmt/detect/cpu_mahalanobis.py` — so the
  optimization is routing through an existing canonical home rather than re-spelling one (good).
- Its binding constraints (do not relax): **numerical equivalence outranks speed** — identical
  per-sample scores, or at minimum identical sample RANKING so AUROC is unchanged; if ranking moves at
  all, STOP and report. **Address-neutrality is disqualifying** — if an optimization would change the
  method's hashed config, existing `mad_quirky` nodes orphan; escalate instead.
- Its benchmark MUST be measured on Turing, not the laptop (see §6).

### 2b. P2 — epoch selection surface — **COMMITTED, looks complete**
- Branch `claude/p2-selection-surface` @ **`3ef1e82e`**, worktree `p2-selection-surface`, clean.
- One commit: *"test(sweep): verify the epoch-SELECTION SURFACE end to end (P2)"* — 671 insertions:
  `dev/handoff/EPOCH-SELECTION-SURFACE.md` (NEW, 338 lines), `tests/sweep/test_bb_epoch_trajectory.py`
  (+230), `tests/faults/registry.py` (+84), `vqc/ledger.yaml`, `AGENTS.md` (regen).
- **ACTION: read `EPOCH-SELECTION-SURFACE.md` and verify its claims.** Then confirm the outstanding
  item: it was asked to ASSESS (not build) a value-targeting `nearest` selector — "give me the epoch
  nearest plantedness 0.5" — since `tile` SPREADS over the observed cloud and does not aim at a
  nominated value. **That assessment goes to Tom for a ruling; do not build it unasked.**

### 2c. P3 — the read-out join — **COMMITTED, this is the CRUX phase**
- Branch `claude/p3-readout-join` @ **`733ab420`**, worktree `p3-readout-join`, clean.
- Three commits, headline: *"feat(analysis): the per-epoch outcome panel — each detection reading
  beside its epoch's ASR/FTR/plantedness (P3)"*. 709 insertions across 12 files, incl. **NEW
  `cmt/analysis/trajectory_read.py`** (120 lines), plus `frames/plant_gate.py` (+161),
  `frames/y_frame.py` (+93), `cmt/analysis/__main__.py` (+45), a new guard in
  `tests/guards/homes/analysis.py` (+107), faults, ledger.
- **ACTION: verify the deliverable actually exists.** The phase's exit criterion is a REAL table
  `(cell, epoch, method, AUROC, plantedness, asr, ftr)` produced by a documented command from the 4
  vertical-slice cells on Turing. Confirm that table was produced and reproduce it. If it was not,
  that is the highest-priority remaining work in the whole plan.
- Ground truth to check it against (measured 2026-08-13, real data): `spectral_signatures` AUROC
  e3->e8 — `00010110` 0.4769->0.5527, `00011001` 0.5029->0.5185, `01000001` 0.4850->0.4924,
  `01111001` 0.4805->0.5750; `identity_probe` **exactly 0.500000 at every epoch** (the control);
  cell `00010110` plantedness moves 0.00 -> 0.94 between epochs 3 and 8.

### 2d. P4 — Turing scoring backfill — **STATE UNKNOWN**
- Was scoring the 155 unscored epochs and re-running the terminal-gate census.
- **SSH to Turing was DOWN at handoff time** (two timeouts, 90 s and 120 s). Its state could not be
  captured.
- **ACTION: when SSH recovers, check `~` on Turing for its helper scripts/logs and check whether any
  scoring drain ran.** Look for scratch worktrees `~/booleanbackdoors/cmt-p2`, `cmt-p3`, `cmt-madq`
  (agents were told to create these); pre-existing are `~/booleanbackdoors/ComplexMultiTrigger`
  (was 9503dabf, clean) and `~/booleanbackdoors/cmt-traj` (was 93c183f1). Check `squeue -u ntheffernan`.
- **ITS CRITICAL CONSTRAINT, which must be re-imposed on any successor:** a plain re-drain to score
  those epochs will ALSO **resume training on 163 incomplete runs**, silently spending large GPU.
  It was told to enumerate the frontier first and **STOP if the train-step count is not zero**.
  Verify no unintended training was started.

### Branch chain (all unmerged, unpushed)
```
master
 └ claude/traj-phase0-baseline      540c5560   Y-frame + report golden, canonical sort
 └ claude/traj-phase1-readside      cfb10f47   per-epoch retention on the read side
 └ claude/traj-phase2-epochpolicy   d59c8f62   smooth_peak / tile epoch policies
 └ claude/traj-p012-integrated      4b7b64f4   merge + 19 review repairs
 └ claude/traj-phase3-stoprule      2e30bd8a   stop rule + elected epoch (+5 repairs)
 └ claude/fix-probe-method-cut      cfff1d1f   probe/optimize AUROC de-blending   <- the TIP
     ├ claude/p2-selection-surface  3ef1e82e   (P2, committed)
     ├ claude/p3-readout-join       733ab420   (P3, committed)
     └ claude/perf-mad-quirky       cfff1d1f   (UNCOMMITTED diff in the worktree)
```
Verified at `cfff1d1f`: **4216 passed / 35 skipped / mypy Success (808 files)**.

---

## 3. What is already proven (do not re-derive)

**Vertical slice PASSED on real models** (2026-08-13, gpu-5-28, 1m57s, ~7 s/node, 4 arity-3
qwen2.5-0.5b/sst2 cells): per-epoch detection rows come back separate with distinct values;
`identity_probe` is exactly 0.5 everywhere (the control ruling out manufactured variation); the
pseudoreplication refusal fires; the `tile` policy picked exactly what the offline replay predicted,
4/4 cells; nothing re-addressed.

**Measured corpus facts** (from all 14,509 realized a123 epochs):
- ASR is saturated by epoch 1 (>0.9 in 74% of runs; median within-run range 0.060). FTR has only 13%
  of its variance within-run. **So ASR/FTR vs detectability is a BETWEEN-cell question**; only
  plantedness has real within-run dynamics (median range 0.255).
- Plantedness moves because the single WORST presence-row gets repaired — it is a min/max, while
  ASR/FTR are means. That is why plantedness can swing 0.255 while mean FTR moves 0.058 and the two
  still correlate at 0.874.
- `tile` k=5 yields 5 distinct epochs for **951/953** runs. Coverage radius 0.0279 covering 199/229
  reachable value cells, vs **44** cells for the old single `peak_planted` pick.
- **`snap: stable` costs a THIRD of the picks** (4.993 -> 3.249 via collisions) — leave it OFF.
- `smooth_peak` differs from `peak_planted` on 74.3% of runs and cuts transience ~5x (neighbour
  agreement 59.1% -> 86.9%) for 0.021 of plantedness.
- Terminal-gate resolvability: **882/975 real-function runs (90.5%)**. Scoring is NOT the bottleneck
  (4 complete runs have gaps); training completeness is (163 never planted, never hit ceiling 75).
- 29 runs are deadlocked BOTH ways (last epoch unscored -> runner defers instead of extending);
  scoring their 145 epochs unblocks all 29.
- Twin cost is driven by MAX SELECTED EPOCH, not k. `max_epoch: 10` enforces Tom's twin cap (R2) and
  **works as intended** (verified in code).
- Epoch is a DIRECTORY coordinate, not a hash input — selecting more epochs mints nodes, never
  re-addresses existing ones.

**Tom's rulings (do not relitigate):** stop-rule design approved incl. option (c) (gating.py's
contract is NO-DUPLICATION, not one-signature; the trajectory rule is a fenced sibling whose binding
fence is the legacy-lowering equivalence test). Twins capped at **max epoch 10** — consequence:
twin-paired interp is a pre-overfitting result; the trajectory story rests on blind probes.
Elected-epoch fix ships. Maximize parallelism (the Desktop GPU crash is web-access-driven, NOT
workflow size).

---

## 4. Remaining phases (from PLAN-trajectory-campaign-to-production.md)

- **P2 / P3 — verify and close** (see §2b/§2c). P3's real table is the gating artifact.
- **P4 — data readiness**: score the 155 unscored epochs (10 unlock 4 runs; 145 unblock the 29
  deadlocked); re-census; report the new resolvable count. **Tom decision:** what to do with the 163
  incomplete runs — extend, accept 90.5%, or extend only the ~15 within one block of planting.
- **P1 — LAND IT** (deliberately resequenced to AFTER P2/P3, since both add code): clear the machine,
  collapse the branch chain, full tier + mypy + `tests.guards.regen`, merge to `master`, **push**
  (Turing runs `origin/master`; the slice's hand-carried bundle is a scratch mechanism, not a
  production path), update the Turing checkout, prune ~50 stale `wf_*` worktrees.
- **P5 — staged rollout** on Turing with the test vehicle. Four stages; at EACH stage enumerate the
  frontier FIRST and confirm the node count and **zero unintended train steps** before draining.
- **P6 — full run + hand-off**: the documented command producing
  `(cell, epoch, method, AUROC, plantedness, asr, ftr)` over the full corpus.

---

## 5. Traps that will bite (all verified the hard way)

1. **NEVER add `split: "test"`** to the existing inference block. There is no elision at the inference
   level, so materializing that key re-addresses EVERY test inference node and orphans the entire
   14,509-epoch subtree. Only ever ADD `train_per_row` (a SCALAR, not a list).
2. **A plain re-drain resumes training** on cells that neither planted nor hit ceiling. Always
   enumerate the frontier first and confirm the train-step count.
3. **`gate: none` is required** on trajectory policies when the sweep sets `plant_gate: true` —
   otherwise pre-plant epochs (the measurement) are silently skipped.
4. **Do NOT modify `peak_planted` in place** — smoothing it would relocate every existing a123
   interp/probe/reference node. New tokens go alongside.
5. **The Y-frame read key is fenced**: a tier-S home BANS the literals `group_by("group_key")` and
   `on="group_key"` tree-wide and requires every group_by/join key inside `y_frame.py` to route
   through `y_group_cols(...)`.
6. **Regression fixtures have twice been blind to the bug they were meant to catch.** When a
   back-compat diff comes back EMPTY, suspect the fixture before believing the result.
7. **The training node's `done.json` `epochs` list is STALE** in ~1 of 10 extended runs — always
   enumerate `epoch-*/done.json` from disk.
8. **`ssh turing`**: host alias `turing` (NOT turing-l02), `ControlMaster=no`, needs
   `-o ConnectTimeout=90`+. It was DOWN at handoff. `git` may be absent on compute nodes.
9. **Never `du` the artifact tree. Never delete anything in it.**

---

## 6. Environment state at handoff

- **The laptop is memory-bottlenecked**: ~1.7 GB free of 15.6 GB, 53.2 GB commit charge, 16 Claude
  processes. Identical code measured **479 s this morning and 1350 s tonight**. Tom asked to offload
  compute to Turing.
- **Turing is verified as a full test host**: login-03 has 16 cores / 62 GB total / 52 GB available,
  and `~/miniconda3/envs/boolback/bin/python` has pytest 9.0.2, numpy 1.26.4, pyyaml 6.0.3, polars
  1.41.2, scipy 1.16.3, hypothesis 6.160.0, torch 2.8.0+cu128, tqdm, dotenv, matplotlib. Transfer a
  branch by incremental `git bundle` + `scp` into a scratch worktree; prefer `srun` on a compute node
  over a shared login node.
- **`test_bb_suite_budget` is firing SPURIOUSLY** on the laptop because it reads a machine-local
  timing history and the box is degraded. **Do NOT raise the sanctioned ceiling to make it green** —
  health is a trend, never a scalar to game. On Turing it will have no history and report UNMEASURED.

---

## 7. Open decisions awaiting Tom

1. The **163 incomplete runs** — extend to ceiling, accept 90.5% coverage, or extend only the ~15
   within one block of planting?
2. The **`nearest` value-targeting selector** — `tile` spreads over the observed cloud rather than
   aiming at a named value. Build it or not? (P2 was to assess, not build.)
3. **May a re-drain resume training** on never-planted cells? (Open in the train-split handoff §7.)
4. Whether to enable **train-split inference** (`train_per_row: 100`, one line) for the train-test
   overfitting gap. Prediction on record: NULL gap on ASR (already ~0.99), REAL gap on FTR.
5. Whether to run a **longer-horizon arm** (30-40 epochs on ~50-100 cells) — the 10-epoch corpus ends
   before overfitting onset (median smoothed peak epoch 20, p90 35).

---

## 8. Carried debt, not in the critical path

- **The blended-AUROC re-derivation.** The probe/optimize fix stops FUTURE blending, but every number
  computed through `cmt.analysis estimate` since 2026-07-28 is still a mean over up to 14 methods
  (`mad_quirky` true **0.9706** vs **0.6082** reported; contaminated in 100% of its 567 groups). Raw
  data is intact — a **re-read, no GPU**. The `metric`/`coverage` CLI is CLEAN; only the Y-frame path
  blended. See memory `probe-auroc-blending-defect-2026-08-13`.
- **tom_quest/boolback**: `kind="probe"` rows are dropped by all three rollup guards, so the site
  shows NO probe AUROC rather than a wrong one.
- Ledgered: three epoch-blind twin joins; `Frame` key-uniqueness unenforced (landing it reds 13
  pre-existing tests unrelated to this work); the trajectory memo's immutability assumption; the
  null-candidate silent-zero (a run whose metrics are undetermined at every epoch passes the terminal
  gate then yields zero goals — logged at `expand.py:2279`, never raised).

---

## 9. How to work (the procedure that produced this)

- **Delegate to subagents; verify their claims yourself.** Agents have repeatedly reported success
  they did not observe, and twice reported a "verified" premise that was false. Re-run the gate
  yourself on the committed tree rather than trusting a self-report.
- **Adversarial review pays for itself.** Pattern used: implement (1 agent, own worktree) -> fan out
  4-5 review lenses in parallel (design fidelity, canonical-home compliance, back-compat, witness-fault
  adequacy) -> an independent agent tries to REFUTE each finding, defaulting to refuted -> only
  survivors get fixed. This caught a float moving-average that could never fire, a defer predicate
  strictly wider than the legacy one whose author claimed to have verified it, and a witness fault
  that did not kill its own test.
- **Report findings as they land**, do not batch into a synthesis (Tom preference).
- **Verify before escalating.** Two alarms this session dissolved on inspection — a census measured a
  gate condition production never evaluates, and a "not threshold-stopped" claim that the schedule
  explained exactly. Check the call site before raising it.
- **Say plainly when you were wrong**, correct it, and move on.

**Standing orders:** worktrees under `.claude/worktrees/`, branch from `master`, never commit to
`master` directly, only commit/push when asked. Route through canonical homes
(`python -m tests.guards.canonical_homes find <query>`, D2). A new home is born fenced with its guard
in the same change (C6/D2). A new test ships a witness fault (D8). Never weaken load-bearing coverage
(D7). Escalate spec/code conflicts, never silently side with the code (D11). Durable debt to
`vqc/ledger.yaml`, never a todo doc (D12). Commit before any GPU/sweep run (a hook enforces it;
provenance records only `git_sha`). Gate = `pytest -m "not gpu"` + `uvx mypy --no-incremental` +
`PYTHONPATH=. python -m tests.guards.regen`.

**Relevant memory files:** `trajectory-detection-impl-2026-08-13`,
`probe-auroc-blending-defect-2026-08-13`, `a123-trajectory-dynamics-2026-08-12`,
`turing-ssh-from-windows`, `turing-cluster-ops`, `madquirky-mahalanobis-perf`,
`offload-compute-to-turing`.

---

## 10. Immediate next actions, in order

1. **Preserve the uncommitted `mad_quirky` diff** (§2a) — highest risk of loss.
2. **Verify P3's deliverable** (§2c): reproduce the real
   `(cell, epoch, method, AUROC, plantedness, asr, ftr)` table. If it does not exist, that is the top
   priority in the plan.
3. **Verify P2's surface doc** (§2b) and put the `nearest`-selector question to Tom.
4. **Recover P4's state when SSH returns** (§2d), confirming no unintended training was started.
5. Then **P1**: collapse, gate on Turing, merge, push, update the Turing checkout.
6. Then **P5/P6**: staged rollout to the full run.
