# September core live W&B cutover procedure

**Status (2026-09-10): PREPARED, NOT EXECUTED.** The orchestrator runs this only after the merged
branch's CPU fragment acceptance, GPU canary, targeted tests, mypy, and Turing full tier are green.
No command in this document has been used to cancel, edit, or resubmit a `cmt-sept-*` worker.

## Verified operating facts

- The pinned login node is **`login-02`**. User systemd is per login node; both sync units carry
  `ConditionHost=login-02`. `loginctl show-user ntheffernan -p Linger` returned `Linger=yes`.
- At the read-only 2026-09-10 inspection, `cmt-sept-core.service` was a transient user unit running
  from `/home/ntheffernan/booleanbackdoors/cmt-sept-core`; its launch checkout was detached at
  `a69ffe9bfad13196021bdd69847fcba2787f4d96`, and 12 `short` plus 4 `long` workers were RUNNING.
- Worker scripts are **baked to files at controller launch**, not rendered for each submission:
  `cmt.sweep.campaign.main()` calls `write_worker_sbatches()` once, then `run_campaign()` keeps only
  their paths. `RealSlurm.submit()` asks `sbatch` to read the path. The live files' mtimes were both
  `2026-09-09 23:04:55-04:00`, confirming they were not rewritten per replacement submission.
- A restart is safe only on the merged controller. `adopt_running()` now assigns live IDs from
  squeue's actual partition, and each reconciliation treats an ID still in squeue as live even if
  sacct exposes a stale `NODE_FAIL` execution. This fences the known requeue-as-death over-submit.
- Training resume is at an **atomically published epoch**, not at an optimizer step. The training
  callback writes weights and that epoch's immutable `done.json` into `epoch-N.tmp`, then
  `tree.finalize_epoch_dir()` publishes both with one rename. On re-entry, `realized_epochs()` scans
  only `epoch-N/done.json`; `R=max(realized)`, the leaf loads `epoch-R`, and trains absolute epochs
  `R+1..N`. An intermediate epoch has no optimizer sidecar, so the accepted resume uses a fresh
  optimizer and restarts block-local sampler order; completed epochs are never retrained. A cancel
  just after the publish line loses at most work already begun in the next epoch (about 20 minutes).
- `WANDB_MODE`, project/campaign labels, and spool settings exist only in campaign `worker_env`.
  They are absent from every function/dataset/training level config and therefore from all node
  addresses. `WANDB_CONSOLE=off` remains hard-coded in the template.
- The W&B 0.29.0 CPU acceptance on Turing job `2272436` selected **`per_fragment`**. After the
  90-second convergence window, uploading train/inference/scoring streams to one run ID retained
  only `train-2` and `scoring-1`; it lost `train-1` and `inference-1`. Three remote fragment runs
  retained all four events exactly once, carried the same full `identity.node_address`, and the
  source stream defined `science/*` against `epoch`. Never append independent 0.29.0 offline
  streams into one remote history.

The read-side join is consequently exact and intentionally simple: group remote runs by
`config.identity.node_address`; within a group, order fragments by the manifest's original
`started_at`, then order each history by its explicit domain axis (`train/step` or `epoch`). Require
one `job_type` each for `train`, `inference`, and `scoring` when all three were produced, and reject
duplicate axis/event rows rather than deduplicating them silently. The deterministic remote ID is
the source chain ID plus fragment kind and a digest of its archive-relative path; it is transport
identity, never a second node key.

Every remote command below is one serial call through the required wrapper and starts by restoring
Slurm's PATH. Never run the quoted inner command directly from the laptop.

## Preconditions and names

On the laptop, in the reviewed worktree:

```bash
git status --short                         # expected: no output
git log -1 --format='%H%n%B'               # expected: reviewed cutover SHA + required trailer
git push origin HEAD:claude/sept-wandb-live
```

Set `CUTOVER_SHA` below to that exact pushed SHA. Do not use a moving branch name as the checkout
target. Expected preflight evidence: the fragment acceptance reports its winning shape and four
events exactly once; the canary job is `COMPLETED 0:0`; the latest full-tier `result.txt` has the
same SHA and `exit_code=0`.

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; hostname; test "$(hostname)" = login-02; squeue -n cmt-sept-core -h -o %i,%T,%P | sort; systemctl --user is-active cmt-sept-core.service'
```

Expected: `login-02`, exactly 16 live rows (12 `short`, 4 `long`), and `active`. Stop if the count or
partition split differs. Record the 16 IDs before changing anything.

## 1. Freeze submissions, fast-forward the launch checkout, restart the controller

Wait until the controller log has printed no `submitted worker` line in the current poll. Then stop
the **controller only**; Slurm workers are independent jobs and remain resident:

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; systemctl --user stop cmt-sept-core.service; test "$(squeue -n cmt-sept-core -h -o %i | wc -l)" -eq 16; systemctl --user is-active cmt-sept-core.service || true'
```

Expected: the worker-count assertion succeeds and the unit prints `inactive` (or `unknown` if the
transient unit was collected). If any worker ends while the controller is stopped, restart the old
unit immediately; do not update a checkout with an unmaintained fleet.

The launch checkout is detached and its configured origin points at another September checkout, so
fetch the reviewed GitHub ref explicitly without changing that remote. The ancestry assertion makes
this a fast-forward and refuses an unrelated history:

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; CUTOVER_SHA=<40-hex-sha>; cd /home/ntheffernan/booleanbackdoors/cmt-sept-core; test -z "$(git status --porcelain)"; OLD=$(git rev-parse HEAD); git fetch https://github.com/Heffnt/ComplexMultiTrigger.git claude/sept-wandb-live; test "$(git rev-parse FETCH_HEAD)" = "$CUTOVER_SHA"; git merge-base --is-ancestor "$OLD" FETCH_HEAD; git merge --ff-only FETCH_HEAD; test "$(git rev-parse HEAD)" = "$CUTOVER_SHA"; /home/ntheffernan/miniconda3/envs/cmt-main/bin/python -m cmt.sweep.campaign check campaigns/sept-core.yaml --repo .'
```

Expected: `Fast-forward`, exact SHA equality, and campaign `OK` with 16 workers over 2 pools. The
command must not read or modify `~/booleanbackdoors/ComplexMultiTrigger` or
`~/booleanbackdoors/cmt-september`.

Restart the existing transient unit when it remains loaded; otherwise recreate its observed launch
shape exactly. This restart is required because the template and campaign YAML are rendered only in
`main()` before the controller loop:

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; if systemctl --user cat cmt-sept-core.service >/dev/null 2>&1; then systemctl --user start cmt-sept-core.service; else systemd-run --user --unit=cmt-sept-core --working-directory=/home/ntheffernan/booleanbackdoors/cmt-sept-core --setenv=CMT_OUTPUT=/home/ntheffernan/booleanbackdoors/cmt-september-output --setenv=PYTHONPATH=. --setenv=PYTHONUNBUFFERED=1 --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 --setenv=PATH=/cm/shared/apps/slurm/current/bin:/usr/local/bin:/usr/bin:/bin /bin/bash -c "/home/ntheffernan/miniconda3/envs/cmt-main/bin/python -u -m cmt.sweep.campaign run campaigns/sept-core.yaml --repo . >> /home/ntheffernan/booleanbackdoors/fleet-september/core.log 2>&1"; fi; systemctl --user is-active cmt-sept-core.service'
```

Expected: `active`. Within one 60-second poll, the controller log must say
`adopted 16 running job(s): short=12, long=4` and must not say `submitted worker`:

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; tail -40 /home/ntheffernan/booleanbackdoors/fleet-september/cmt-sept-core-controller.log; grep -F "#SBATCH --signal=B:USR1@180" /home/ntheffernan/booleanbackdoors/fleet-september/cmt-sept-core_short.sbatch; grep -F "export WANDB_MODE=offline" /home/ntheffernan/booleanbackdoors/fleet-september/cmt-sept-core_short.sbatch; grep -F "export WANDB_CONSOLE=off" /home/ntheffernan/booleanbackdoors/fleet-september/cmt-sept-core_short.sbatch; grep -F "cmt.sweep.wandb_spool spool" /home/ntheffernan/booleanbackdoors/fleet-september/cmt-sept-core_short.sbatch'
```

Expected: all four fixed strings and the 12/4 adoption line. Stop if there is any surplus submit.

## 2. Install and verify the pinned login-02 sync timer

No unit contains a key. W&B reads the login already present in the user's normal client context;
never inspect, copy, grep, or move either credential location.

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; test "$(hostname)" = login-02; install -m 0644 /home/ntheffernan/booleanbackdoors/cmt-sept-core/ops/systemd/cmt-wandb-sync.service /home/ntheffernan/.config/systemd/user/cmt-wandb-sync.service; install -m 0644 /home/ntheffernan/booleanbackdoors/cmt-sept-core/ops/systemd/cmt-wandb-sync.timer /home/ntheffernan/.config/systemd/user/cmt-wandb-sync.timer; systemctl --user daemon-reload; systemctl --user enable --now cmt-wandb-sync.timer; systemctl --user list-timers --all --no-pager | grep -F cmt-wandb-sync'
```

Expected: one timer row, `loaded active waiting`, on `login-02`. The status and alert surfaces are:

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; cd /home/ntheffernan/booleanbackdoors/cmt-sept-core; PYTHONPATH=. /home/ntheffernan/miniconda3/envs/cmt-main/bin/python -m cmt.sweep.wandb_spool status --spool-root /archive/ntheffernan/cmt-september-wandb/pending; PYTHONPATH=. /home/ntheffernan/miniconda3/envs/cmt-main/bin/python -m cmt.sweep.wandb_spool status --spool-root /home/ntheffernan/booleanbackdoors/fleet-september/wandb-pending; tail -20 /home/ntheffernan/booleanbackdoors/fleet-september/wandb-sync-alerts.jsonl 2>/dev/null || true; journalctl --user -u cmt-wandb-sync.service -n 20 --no-pager'
```

Expected status JSON includes `oldest_pending_age_seconds`, `pending_bytes`, and counts. A retry
leaves the archive in place, advances bounded `next_attempt_at`, and writes one JSON line only when
that manifest's failure fingerprint changes.

## 3. Cycle all 16 workers at published epoch boundaries

Cycle **long first (4), then short (12), one worker at a time**. This preserves each QOS's 4/12
shape and keeps the long-pole capacity from being the last old-template residue. Never issue a
name-wide `scancel`, never use Slurm requeue, and never start the next worker until the replacement
is RUNNING and the total is again 16.

For one chosen live job ID, record its current publish count, then run this watcher as a detached
login-node user unit. It cancels exactly that ID only after a new atomic epoch publication line:

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; JOB=<job-id>; LOG=/home/ntheffernan/booleanbackdoors/fleet-september/cmt-sept-core-${JOB}.out; test -f "$LOG"; BEFORE=$(grep -c "^\[train\] saved .* weights for epoch [0-9][0-9]*$" "$LOG" || true); systemd-run --user --unit=cmt-wandb-boundary-${JOB} --setenv=PATH=/cm/shared/apps/slurm/current/bin:/usr/local/bin:/usr/bin:/bin /bin/bash -c "while test \$(grep -c '^\[train\] saved .* weights for epoch [0-9][0-9]*$' '$LOG' 2>/dev/null || true) -le $BEFORE; do sleep 2; done; scancel '$JOB'"'
```

Expected: the transient watcher starts. Poll it in later short wrapper calls; after it exits, the
old ID is `CANCELLED`, exactly one replacement ID appears, and the replacement's rendered-script
log header reports the cutover SHA. Then assert fleet shape before choosing the next ID:

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; squeue -n cmt-sept-core -h -o %i,%T,%P | sort; test "$(squeue -n cmt-sept-core -h -t RUNNING -p short -o %i | wc -l)" -eq 12; test "$(squeue -n cmt-sept-core -h -t RUNNING -p long -o %i | wc -l)" -eq 4'
```

Repeat for all four original `long` IDs, then all twelve original `short` IDs. Because each new job
gets a new `SLURM_JOB_ID`, its `/tmp/wandb_${USER}_${SLURM_JOB_ID}` is isolated from both the old
worker and every co-resident worker.

## 4. First-fragment live verification

After the first replacement has emitted a tracked train/inference/scoring fragment, boundary-stop
that replacement once as above. Its EXIT trap must preserve the worker rc, archive its complete
node-local W&B tree, and create exactly one manifest beside exactly one archive:

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; JOB=<replacement-job-id>; find /archive/ntheffernan/cmt-september-wandb/pending/$JOB -maxdepth 1 -type f -printf "%f %s\n" | sort; cd /home/ntheffernan/booleanbackdoors/cmt-sept-core; PYTHONPATH=. /home/ntheffernan/miniconda3/envs/cmt-main/bin/python -m cmt.sweep.wandb_spool status --spool-root /archive/ntheffernan/cmt-september-wandb/pending'
```

Expected: one `.tar.gz`, one `.manifest.json`, manifest state `pending` (or already `synced`), a
nonempty full-chain `node_address`, run ID, fragment kind, original timestamps, archive SHA-256 and
byte count. The source remains `/tmp`; no SDK-file tree appears under CephFS home.

Let the timer consume it (or start the oneshot once), then query state without exposing credentials:

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; systemctl --user start cmt-wandb-sync.service; systemctl --user show cmt-wandb-sync.service -p Result -p ExecMainStatus; grep -R -F '"state": "synced"' /archive/ntheffernan/cmt-september-wandb/pending/<replacement-job-id>/*.manifest.json'
```

Expected: `Result=success`, `ExecMainStatus=0`, atomic state `synced`, and nonempty
`verified_run_ids`. The service has already used the W&B API to prove every named remote run exists.
Use the acceptance-proven `per_fragment` shape and join the collection on
`identity.node_address`. In the W&B runs table, confirm train curve, epoch science, and provenance.

Finally, for every node address in that manifest, verify the artifact exists in the unchanged seed-3
tree and that recomputing expansion with tracking disabled yields the same address set:

```bash
bash ~/turing_ssh.sh 'export PATH=/cm/shared/apps/slurm/current/bin:$PATH; cd /home/ntheffernan/booleanbackdoors/cmt-sept-core; export CMT_OUTPUT=/home/ntheffernan/booleanbackdoors/cmt-september-output PYTHONPATH=. WANDB_MODE=disabled; /home/ntheffernan/miniconda3/envs/cmt-main/bin/python -m cmt.sweep.campaign check campaigns/sept-core.yaml --repo .; /home/ntheffernan/miniconda3/envs/cmt-main/bin/python ~/read_sept_drained.py | grep -F '<manifest-node-address>' | head -1'
```

Expected: campaign check remains `OK` and the extractor returns the exact full address already
carried by the W&B manifest. Environment-only tracking cannot create a second address.

## Cost and rollback

- Controller stop/fast-forward/restart costs **0 GPU-minutes**: no worker is cancelled.
- The proven worst-case cycle cost is **16 workers × one in-progress epoch × about 20 minutes =
  320 GPU-minutes**. The boundary watcher polls every 2 seconds after the atomic publish, so expected
  discarded training is only the tiny prefix of the next epoch; the 320 figure is the conservative
  budget, not a claimed observation. Replacement vacancy is at most one worker at a time and is
  reported separately as scheduler latency, not GPU compute.
- If the first replacement shows a frozen log, missing archive, invalid digest, API verification
  failure, schema drift, or address mismatch, stop cycling. Leave every unsynced archive untouched,
  set future replacement scripts back to `WANDB_MODE=disabled`, restart only the controller using
  the sequence above, and report the canary/cutover evidence. Never roll back by deleting artifact
  nodes or by re-pinning a dataset.
