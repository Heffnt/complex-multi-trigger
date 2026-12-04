# HANDOFF — the trajectory session, orchestrator's account (2026-08-14)

**For the agent picking this up.** Written at session close. This is the NARRATIVE and the STATE; the
technical surfaces live elsewhere and are routed to, not restated (D25):

- what the two new capabilities are and how to use them → `HANDOFF-trajectory-capabilities.md`
- the full `epoch:` YAML reference → `EPOCH-SELECTION-SURFACE.md`
- the overnight campaign's own record → `HANDOFF-overnight-2026-08-14.md`
- the governing plan this session executed → `PLAN-trajectory-campaign-to-production.md`
- the state this session INHERITED → `HANDOFF-RESUME-trajectory-detection.md`

---

## 1. What this session did

It began by following `HANDOFF-RESUME-trajectory-detection.md`, written at an account switch with
**four agents still running and nothing merged**. Over the session it:

1. **Recovered work that was about to be lost.** The `mad_quirky` optimization was sitting
   uncommitted in a scratch worktree. So, later, were three more agents' outputs. See §4 — this was
   the single most repeated failure of the session.
2. **Verified the P3 deliverable on real data** — the `(cell, epoch, method, AUROC, plantedness,
   asr, ftr)` table, reproduced from the real Turing tree and matching the prior session's
   hand-measured ground truth exactly. Proof table committed at
   `dev/handoff/slice_trajectory_full.csv` (1,535 readings).
3. **Landed P1**: collapsed the 6-branch chain, gated it, merged to `master`, pushed.
4. **Built what Tom ruled on**: the `nearest` value-targeting epoch policy; train-split inference on
   all 12 a123 sweeps; the ceiling lowering; and the overfitting stop rule.
5. **Ran a GPU campaign** for ~14 h at 6 then 12 workers.
6. **Re-derived the blended-AUROC corpus** (read-only, no GPU).
7. **Survived a laptop crash** that killed three in-flight agents; recovered all of their work.

## 2. Where everything is

**`origin/master`** carries: the P2+P3 collapse, `cmt/analysis/trajectory_read.py`, the `nearest`
policy, `train_per_row: 100` on all 12 a123 sweeps (with a TEST pinning the inference address), the
ceilings (50 except jailbreak 52 / jailbreak_g3 60 / refusal 72), the `stop:` block enabling the
overfitting rule, the AUROC re-derivation, and every handoff doc.

**`claude/recover-post-crash`** (pushed, NOT yet merged at time of writing) carries the `mad_quirky`
merge + a ledger correction + `HANDOFF-trajectory-capabilities.md`. A successor agent was left
finishing its gate (SLURM `2163002`) and pushing it. **CHECK whether that landed** before assuming.

**Turing** — both checkouts run OFF-MASTER code and neither has this session's work:
`~/booleanbackdoors/ComplexMultiTrigger` is 36 commits ahead on `publisher-at-master` (NEVER force
it to master — see the memory `turing-checkout-diverged-from-master`), and `~/booleanbackdoors/cmt-campaign`
is the campaign's own clone. The campaign's fence specs are GENERATED copies and carry the OLD
stop rule.

## 3. The campaign: stopped deliberately, not finished

Tom released the GPUs to end the session. Final verified state:

| | |
|---|---|
| fence integrity | **0 of 362 never-started cells trained**, 50+ consecutive audits, held to the end |
| trained | **1,170 epochs across 67 cells** in the final ~14 h |
| Stage 1 (scoring) | **COMPLETE — 152/155**, 30/33 runs fully measured |
| throughput | ~57-67 epochs/h at 6 workers, **~106-129/h at 12** (roughly linear) |
| approved scope | 71 cells / ~3,647 epochs to ceiling — **the remainder is simply not done** |

The 3 unscored epochs are `qwen306b-unsloth`, structurally uncovered by any a123 spec. Nobody
guessed a spec for them; don't.

**The fence is the thing to preserve.** Tom approved extending 71 partially-trained cells and NOT
starting the 362 that had never begun. A naive drain of the 12 a123 sweeps would start **344**
trainings, 281 of them never-started. The mechanism is generated cell-scoped specs
(`~/booleanbackdoors/cmt-campaign/sweeps/p5_traj_fence/`) plus a runtime auditor `~/p5/fence_audit.py`
that exits non-zero on breach. If you resume the campaign, re-verify the fence every cycle.

## 4. HOW TO WORK HERE — read this before delegating anything

**Every single delegated agent left its work uncommitted.** Four for four overnight, then three more
at the crash. Two reported success they had not observed. One shipped a `fence_audit.py` that was an
unterminated docstring and had never run — while 6 GPUs were already spending against the fence it
claimed to verify. **Treat "agent finished" as a prompt to inspect, never as a result.** The harness
fires a completion notification while an agent is still working, so a report can arrive mid-gate.

**The orchestrator was wrong at least five times too**, each caught only by re-checking:
- a commit message asserting a collaborator had stopped (it was mid-gate) and asserting a gate that
  had not yet run;
- "the blend is the unweighted mean" — generalised from single-method rows where both residuals are
  trivially zero; it is count-weighted;
- a "durable timing-store pollution" concern that dissolved on reading the code (bounded 5-run window);
- a census join on the wrong key shape, producing an alarming-but-false result;
- **relaying a fabricated subagent claim** — an agent asserted a transcript search it had never
  received, and it was passed on to Tom as fact.

The pattern is always the same: **a conclusion stated before it was checked.** The discipline that
works is boring — run the check, quote the output, and separate what you VERIFIED from what you
INFERRED.

**Traps that cost real time today:**
- **The stale local `master` ref.** `git push origin HEAD:master` updates the remote but leaves the
  local `master` branch behind. THREE agents concluded "feature X is not on master" from
  `git grep … master`. **Always spell `origin/master`.**
- **The dirty-tree hook checks the WRONG tree.** It inspects the LOCAL worktree while a Turing launch
  reads the remote checkout, so a dirty laptop blocks a legitimate cluster run. Cost ~1 h of
  five-worker capacity. Keep the local tree clean before any long campaign.
- **Turing compute nodes lack `git` AND `git-lfs` on PATH.** Without git, the steering-hook tests all
  ERROR; without git-lfs a clone's checkout ABORTS PARTWAY, leaving a tree that looks populated but
  has 0 tracked files. Both are in spack —
  `.../git-2.42.0-c23xawzxuuq5k2rkaihqrzuwpkokzycz/bin` and
  `.../git-lfs-3.6.1-av7yk56c6ox5hrvhuivmqu2paza6lxkx/bin`. Put both on PATH and assert the tracked
  file count before trusting a gate.
- **Turing can reach GitHub.** Clone directly from origin rather than shipping bundles.
- **Never size a campaign from `traj_terminal_census.jsonl`.** It grades completeness at a uniform
  ceiling 75 that the runner never evaluates; it overstated the work 2.3x. Enumerate the frontier
  through `build_frontier` + `_train_step_state` instead (`~/p4_frontier.py` does exactly this).
- **Pending jobs are not contention.** `short` once had 61 pending jobs while 19 nodes sat idle —
  all blocked on dependencies, reservations, or the per-user QOS. Check `squeue -o '%r'` REASONS.

## 5. What is left

**Needs a decision from Tom** — none of these should be actioned unasked:
1. **Regenerate the fence specs?** The running campaign used the OLD stop rule. Adopting the new
   MA(3)/0.98 rule would **un-complete 418 runs** and restart them (~18,459 epochs upper bound).
2. **The train-split backfill.** Enabled in config, never drained. ~10.8-11.6M generations.
3. **The long-horizon arm** Tom deferred with "maybe we do this after" — the corpus ends before the
   median smoothed peak (~epoch 20), so the decay phase is currently unobservable.
4. **The 3 unreachable `qwen306b` epochs.**

**Carried debt, safe but unfinished:**
- **42 `wf_693421f8-*` worktrees** hold an interrupted per-method paper-fidelity fleet — each a staged
  diff correcting a detection method's constants against its reference implementation, with a pinning
  test. Recovery patches are committed at `dev/handoff/SALVAGE-*.patch`; **none applied**. Do not
  prune those worktrees.
- **`wf_6f06d840-6d6-6`** holds ~12k uncommitted lines. Also salvaged, also unapplied.
- **The `cmt-a123-verify` heal timer relaunches a FINISHED driver** — its `"driver DONE"` guard reads
  only the last 4 KB of a marker the driver appends past (`verify_a123.py:291`). Harmless work, but
  it parks 8 GPUs and records off-master shas. One-line fix: read the whole marker, or write the
  sentinel last.
- **The ETA estimator Tom asked for was lost in the crash and never built.** It should predict each
  run's actual stopping epoch from the trajectories of runs that already planted, and model the tail
  where workers outnumber claimable cells — not Σ(ceiling − realized), which systematically overestimates.
- `~/cmt-verify` on Turing is a broken half-checkout; make a fresh clone rather than repairing it.

**Relevant memory files:** `turing-gpu-budget-2026-08-14`, `turing-checkout-diverged-from-master`,
`census-ceiling-lens-overstates-work`, `agent-finished-notification-is-not-proof`,
`dirty-tree-hook-checks-the-wrong-tree`, `a123-overnight-heal-relaunch-defect`,
`probe-auroc-blending-defect-2026-08-13`, `trajectory-tom-rulings-2026-08-14`.
