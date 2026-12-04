# cmt.sweep — orchestration

## Orientation

`cmt.sweep` is orchestration: expand the base cross-product, then runner / frontier / claim / prune,
behind a goal-kind registry where every kind self-registers (intent: the `runner.py` / `goals.py` /
`prune.py` docstrings). This file is scoped operating knowledge for writing a sweep or editing the
expander; repo-wide orders, the layer DAG, vocabulary, and gotchas live in the root `AGENTS.md` and
are not restated here.

## Standing orders

- Sweep is CPU-only — it never imports a GPU / torch / vllm module or a research layer directly; it drives the stage leaves by spawning subprocesses, and research kinds self-register via opt-in import (D5).
- Every goal kind self-registers — the expander and runner carry zero hard-coded kind names; adding a kind touches its one registration point (C7).
- Invalid config fails loud at EXPAND time, not silently later in the build — poison strategy (`samples_per_row` / `backdoor_ratio` / scheme), a multi-valued `epochs` list, and per-row behaviour keys are all validated at expansion (C3).

## Operating procedures

### Writing a sweep YAML (`sweeps/`)

- Per-stage axis blocks (`functions`, `dataset`, `training`, `inference`, `scoring`, …); a list value on an axis is that axis's choices, cross-producted across axes.
- Paired rows (a specific eval dataset + epoch, a behavior + target) are a **list of fully-specified dicts on one axis** (e.g. `eval: [{dataset: mmlu}, {dataset: gsm8k}]`) — there is no `parameter_sets` block.
- The `dataset` axis is a flat list of bare registry names (`dataset: [sst2, mmlu]`); the expander resolves each to its raw-pin address — YAML never carries a pin.
- Runtime-only directives are never hashed: `plant_gate`, `train_until_planted` (including its `stop:` rule and the `epoch: elected` token that reads the rule's verdict), and the `reference` (twin) axis are ceilings / side-branches, invisible to every content hash.
- `train_until_planted` takes an optional `stop:` block — `{smoothing: {...}, any: [{clause: …}, …]}` — the general trajectory rule (`cmt.metrics.stop_rule`); absent, it lowers to identity smoothing + one threshold clause, which is exactly today's behavior. Both levels of the directive REJECT unknown keys rather than ignoring them.
- `criterion.threshold` is ONE bar with two consumers: raising it for the stop rule also raises the **plant gate**. To decouple, leave `criterion.threshold` alone and spell `at_least:` on the threshold clause.
- The frontier is cell-grouped: `runner.py` orders goals by first-seen cell, and `method:` order applies only within a cell, so trailing an expensive method does not deprioritize it. Remove it from the roster instead; built nodes stay valid, and re-adding it drains only the remainder.

### Running a campaign (`campaigns/*.yaml`)

A campaign is one choice-file driving the ONE controller (`cmt/sweep/campaign.py`) — there is no
second controller and no separate cluster-shape file (ledger `fleet-campaign-consolidation`).

```
python -m cmt.sweep.campaign check  campaigns/imech.yaml   # validate + summarize + REFUSE a repo skew
python -m cmt.sweep.campaign render campaigns/imech.yaml --pool short
python -m cmt.sweep.campaign run    campaigns/imech.yaml   # write per-pool sbatches + drain
python -m cmt.sweep.campaign status campaigns/imech.yaml   # pool targets + squeue by state
python -m cmt.sweep.campaign stop   campaigns/imech.yaml   # scancel -u $USER -n <job_name>
```

- **`cluster.repo` is the WORKERS' checkout, not the controller's — `check` before every launch.**
  It is what `@@REPO@@` renders to, and provenance stamps only the WORKER's `git_sha`, so a
  controller in checkout A against a file naming B builds every node from B's code. Spell it
  `.` / `self` / omit for "this controller's checkout", or pass `--repo <path>` — never hand-write
  a re-pinned copy. `check` prints both checkouts with their HEADs and exits 2 unless they are
  provably the same code (`--allow-repo-skew` overrides; an unreadable cluster path is
  unverifiable, not clean). Why: the `campaign.py` docstring.

- **`job_name` is the fleet's identity.** Adopt-on-restart lists live jobs by `squeue -n <job_name>`
  and `stop` cancels by the same name, so two campaigns running at once MUST carry distinct
  `job_name`s — a second controller on a shared name adopts the first's workers, co-mingles the two
  campaigns, and cancels them together at the first drain. Give a side campaign its own name and
  its own (small) pool. The same holds across live chains: a successor chain's wait counts its
  predecessor's jobs by `squeue -n`, so no two live chains share a `job_name`. Renaming is free;
  `job_name` hashes into no node address.
- **Pools exist because GPU headroom is per-QOS, not global.** Turing: `short` caps at 12 GPUs,
  `long` adds 4 (16 total). Pools are filled in file order, so the primary comes first and the
  adopt overflow parks on the last. A one-worker pool is the right shape for a small side campaign
  contending with a live fleet — check per-partition headroom, not the total, before raising it.
- **The `cluster:` block is optional** and defaults to the deployed Turing shape (output root,
  `slurm_bin` / `git_bin`, `log_dir`, conda activation) — except `repo`, whose default is the
  controller's own checkout (above). Point a scratch/second checkout at itself with a two-line
  `cluster:` block; never edit the worker template for it. The output root defaults to the
  production tree, so a campaign that is not a production run spells `cluster:`.
- **One `tail` answers "is the controller alive".** Every launch path — foreground,
  `systemd-run --user … --foreground`, or a detached child — appends the same event stream
  (adopt / submit / drop / drain / stage boundary) to `<log_dir>/<job_name>-controller.log`, and
  `status` prints that path. Worker stdout is `<log_dir>/<job_name>-%j.out`.
- **Launch the controller under `systemd-run --user --unit=<job_name> …`, never `nohup … &`.** A
  nohup controller stops making progress silently, often alive and hung while holding its
  `job_name`. Before declaring one dead, check all three login nodes by IP (login-01/02/03 =
  130.215.178.31/.32/.33) and kill a hung one by PID on its own node. A quiet controller log is
  normal between stage boundaries, and `pgrep -f` matches your own ssh command string.
- **A full fleet is not a building fleet.** Before trusting an overnight run, count fresh
  `done.json` (`find $CMT_OUTPUT/artifacts -name done.json -newermt '-30 minutes'`) and where they
  landed, read worker `.out` tails for `BLACKLISTED` / `failed (attempt n/3)`, and collapse
  `build FAILED at` lines to method and model; `dev/tools/campaign_watchdog.py` measures all three.
- **A chain's wait on its predecessor is a conjunction of three signals:** the anchored stamp line
  (`^\[chain [^]]+\] CHAIN COMPLETE `, never the bare marker, which the predecessor's WAIT-START
  and heartbeat lines contain), zero predecessor jobs in `squeue` by job name, and the
  predecessor's systemd unit inactive. Check it reads 0 matches on the live predecessor's log
  before installing it. Stop a chain with `systemctl --user stop <unit>`, then
  `scancel -u $USER -n <job_name>`, never a bare `scancel -u $USER`.

### Deleting weights: two homes, both DORMANT-by-default

Each carries its law in its own module docstring, beside the code — read there, not here (D13):

- **Adapter retention** (`cmt/artifact_tree/prune.py`) — a campaign may set top-level
  `retention: final_epoch_only`; `keep_all` is the default and preserves today's tree. The
  controller exports it to workers as runtime-only policy: it never enters a sweep spec, level
  config, node address, or content hash. The eligibility predicate (a completed `score.json`, never
  the final realized epoch), the `pruned.json` removal record, the loud pruned-adapter read check,
  and the existing-tree CLI (`python -m cmt.artifact_tree.prune`) all live in that docstring.
- **Checkpoint-weight pruning** (`cmt/sweep/prune.py` + `tools/prune.py`) — **deferred; do not
  run.** Dormant structurally, by non-wiring rather than a toggle: nothing in the worker loop
  imports it, and `--apply` is never passed against a tree that still has nodes to build. The one
  sanctioned carve-out (`--frozen`, plus the `--sidecars` / `--adapters` that ride on it) and the
  activation runbook live in that docstring (moved 2026-07-27, D13 eviction).
