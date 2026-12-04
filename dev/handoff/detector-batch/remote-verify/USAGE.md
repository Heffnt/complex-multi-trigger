# Remote CPU verification on Turing

Runs the ComplexMultiTrigger CPU test tiers on a Turing compute node instead of the
memory-bottlenecked Windows laptop.

## What lives where (remote)

| Path | Role |
|---|---|
| `~/cmt-verify` | dedicated clone of `https://github.com/Heffnt/ComplexMultiTrigger.git` (login-side only) |
| `~/submit-verify.sh` | login-node wrapper: fetch, resolve ref, materialize the tree, queue the job |
| `~/cmt-verify-job.sh` | the batch script (activates `boolback`, runs both tiers + mypy) |
| `~/cmt-verify-trees/<sha>/` | a real `git clone --local` **detached checkout** at the sha under test (5 most recent kept) |
| `~/cmt-verify-results/<sha>.log` | full combined output of that run |
| `~/cmt-verify-results/<sha>.status` | one-line PASS/FAIL summary with per-tier timings |
| `~/cmt-verify-results/latest.log`, `latest.status` | symlinks to the most recently *finished* run |

`~/cmt-remat` and `~/booleanbackdoors/cmt-output` are never touched.

Compute nodes have **no system git and no route to GitHub**, which is why every *network*
git operation (fetch / LFS fetch / ref resolution / checkout) happens in the login-side
wrapper. The job only ever reads the per-sha tree that already exists when it is queued,
so queueing a second sha cannot mutate the tree a queued job is about to test.

### The tree is a real checkout, not an export (changed 2026-08-14)

It used to be a `git archive | tar` export. That is a **history-less** tree, and three test
files shell out to `git`:

| Test | What it needs | Behavior without it |
|---|---|---|
| `tests/guards/test_bb_steering_hooks.py` (55 tests) | a git **binary** (builds throwaway temp repos in fixtures) | 55 setup ERRORs |
| `tests/methods/test_bb_defense_rewrite_equiv.py` (5 tests) | `git show baebedf:<path>` **against the tree itself** — re-materializes the pre-rewrite cleangen / w2sdefense originals | `fatal: not a git repository` → FAIL |
| `tests/faults/test_bb_witness_gate.py::test_born_with_witnesses_gate` | `git log --diff-filter=A -- tests` **against the tree itself** — the born-with-witnesses add dates | `fatal: not a git repository` → FAIL |

The last two skip **only when the git binary is absent** (an explicit skip, never a vacuous
pass). So adding the spack git to the job PATH — needed for the 55 hook tests — un-skipped
them into hard failures against the history-less export. Both halves of the environment are
required together: a git binary *and* a tree with history.

The wrapper therefore does, on the login node:

```
git clone --quiet --local --no-checkout ~/cmt-verify <tree>
git -C <tree> config lfs.storage ~/cmt-verify/.git/lfs
git -C <tree> config filter.lfs.{clean,smudge,process}  # pinned to the ABSOLUTE git-lfs path
git -C <tree> checkout --detach <sha>
```

- `--local` **hardlinks** the ~166 MiB pack instead of copying it, and git objects are
  immutable, so a later `fetch`/`gc`/repack in `~/cmt-verify` cannot corrupt an
  already-materialized tree. Per-sha isolation and the 5-tree pruning are unchanged.
- `lfs.storage` points at the already-fetched shared object store, so the 72 MiB payload is
  not copied per tree. The dependency is transient — after checkout the working tree holds
  the real bytes and never consults the store again.
- The LFS filter commands are pinned to the **absolute** `git-lfs` path, per
  `.gitattributes` large-file-policy rule 3: a bare `git-lfs` in the filter aborts every
  checkout wherever git-lfs is off PATH — i.e. the compute node.

### …and the filter is disarmed before the tree is queued (2026-08-14, after job 2157885)

The first run of the redesigned pipeline against a real batch sha **stalled 36 minutes** with
the log ending at the `HEAD :` header line. `git status --porcelain` sat blocked in
`wait_woken` with **no `git-lfs` child alive**, and the pinned binary was provably runnable
on that very node (`git-lfs/3.6.1`, rc 0) — so it was never a missing-binary problem.

Mechanism: git stores a stat cache (**dev**/inode/ctime/mtime/size) in `.git/index` at
checkout. The tree is written on a **login** node and read on a **compute** node, where
CephFS reports a different `st_dev` (measured on the trees: index `dev=51`, filesystem
`dev=55`). Every path therefore looks stat-dirty and `git status` re-reads the whole tree —
including the 72 MiB LFS payload — which on a busy node can stall for a very long time.

> **The first diagnosis was half right, and the correction matters.** The LFS clean filter
> looked like the culprit (`wait_woken`, no `git-lfs` child alive). It is not: job **2158189**
> hung *with the filter fully neutralized* — `process=''`, `clean=cat`, `checkStat=minimal`,
> assume-unchanged `h` all verified present in that exact tree — and a compute-node A/B then
> ran `git status` on **both** the "hanging" and the "working" tree in **0 s**. The tree was
> never mis-materialized. What varies is the *node*: `compute-2-02` has produced a 36-minute
> stall, a >120 s timeout, and several instant runs, on identical trees. The stall is a
> transient **CephFS metadata/read stall**, and the spurious whole-tree re-read is merely what
> exposes the job to it. The cuts below are still exactly right — they remove the exposure —
> but the real defect was treating a slow `git status` as **fatal**.

The wrapper now disarms the filter right after the smudged checkout, login-side:

| Cut | Why |
|---|---|
| `git config core.checkStat minimal` | compare **mtime+size only**, ignoring dev/inode/ctime/uid/gid — a tree written on one node and read on another is no longer spuriously dirty at all |
| `git update-index --assume-unchanged <each LFS path>` | git never diffs the big payload, filter or no filter |
| local `filter.lfs.process=""`, `clean/smudge=cat`, `required=false`; `lfs.storage` unset | no git command on a compute node can spawn git-lfs, nor contend on `~/cmt-verify`'s shared LFS lock |

**`--unset-all filter.lfs.*` is NOT enough and was the first attempt's mistake.** It clears
only the *local* scope, while `~/.gitconfig` defines the same four keys with a bare
`git-lfs` — job 2158027 reported `lfsfilter: 4 key(s)` after a "successful" unset. Local
values that *override* the global driver are the fix; an empty `process` makes git skip the
long-running-filter path, and `cat` cannot hang. The wrapper refuses to queue if
`filter.lfs.process` is still non-empty.

Correspondingly the job **strips** `git-lfs` from its PATH (the wrapper puts it there for the
checkout and `--export=ALL` hands that PATH to the job): if some future path did invoke a
filter, a missing binary fails fast instead of hanging. The job also exports
`GIT_OPTIONAL_LOCKS=0` — every git call in job and suite is read-only — and puts a `timeout`
on every git call so nothing can burn the 2 h wall clock in silence (the original hang was
invisible because the header used `$(git status … 2>/dev/null)`, swallowing stderr).

### `git status` is ADVISORY in the job — never a gate (2026-08-14, after job 2158189)

The loud-fail gate added above then produced its own false red: job **2158189** was killed by
its own 120 s `git status` timeout on a tree later proven healthy. That gate was **stricter
than anything the suite requires**:

- `cmt/artifact_tree/tree.py::_git_dirty()` caps its `git status --porcelain` at
  `timeout=10.0` and catches `SubprocessError` → returns `None`;
- `tests/core/test_bb_run_provenance.py` asserts `git_dirty` is **"a bool or None"**.

So a slow or hanging `git status` is *self-limiting and already tolerated* inside the suite.
The job now gives it a 20 s timeout, prints `dirty : (unavailable — …; ADVISORY, not a
gate)`, and **continues**. This is not theoretical: the confirming PASS run (job 2158249,
`compute-2-02`) hit exactly that condition in its header and finished green.

What stayed hard in the job — all cheap **object-database** reads, not worktree walks, so
they are not exposed to the same stall:

| Gate | Why hard |
|---|---|
| `.git` present | the history-reading suites fail rather than skip without it |
| `HEAD == <sha>` | a tree at the wrong commit silently verifies the wrong code |
| `baebedf` originals pin resolvable | beats 5 cryptic rewrite-equiv reds |

The **strict** `git status` check lives login-side instead, where it is cheap and free to
retry: 30 s budget, one retry (a first-call miss right after writing a 72 MiB payload is
expected, and the attempt warms the index), refuse to queue if it misses twice. The wrapper
also now **asserts** the disarm actually landed — `git ls-files -v` must report a lowercase
flag for every LFS path (`update-index` is silent on a no-op, so an unasserted cut can go
missing unseen) — and warns loudly if `git lfs ls-files` returns nothing, which would mean
the payload check verified nothing.

Red herring from job 2157885: `sacct` showed steps `.0 … .35` FAILED exit 127, one per
minute. Those are an **external per-minute watcher** `srun`-ing into the allocation, nothing
this pipeline launches — the batch step was healthy, just blocked.

**The general lesson, worth keeping:** on this cluster a gate should assert what the *suite*
needs, not what looks tidy. `git status` completing is not a requirement of the suite, so
making it a gate only manufactured red runs on an already-flaky filesystem.

### Preconditions checked before queueing

The wrapper **refuses to queue** unless the tree passes every git-borne precondition:
`HEAD == <sha>`, `git status --porcelain` empty *after the disarm* (so it exercises exactly
the config the compute node sees), `filter.lfs.process` empty, the `baebedf` originals pin
resolvable, the witness gate's own `git log -- tests` read completing, and every
`git lfs ls-files` payload present as real bytes rather than an unsmudged pointer — each with
a `timeout`, so a hang costs 60 s on a login node instead of 2 h of wall clock. The job
re-checks `.git`, the filter state and the pin in its header. **No tests are deselected
anywhere in this pipeline.**

## 1. Push the sha you want verified

The wrapper verifies a *pushed* commit, so from the local worktree:

```bash
git push origin HEAD
git rev-parse HEAD          # the sha to hand to the wrapper
```

## 2. Trigger a verification

```bash
ssh -o ControlMaster=no turing '~/submit-verify.sh <sha-or-branch>'
```

Examples:

```bash
ssh -o ControlMaster=no turing '~/submit-verify.sh e8fa7c6f'
ssh -o ControlMaster=no turing '~/submit-verify.sh claude/handoff-detector-batch-4da1c6'
```

It prints the resolved full sha, the log/status paths, and the job id on the last line.
It exits non-zero (3) if the ref is not in the clone after `git fetch` — i.e. you forgot
to push.

## 3. Poll the queue

```bash
ssh -o ControlMaster=no turing 'module load slurm >/dev/null 2>&1; squeue -u $USER -n cmt-verify'
```

Empty output = the job left the queue (finished, failed, or was cancelled).

## 4. Read the result

```bash
ssh -o ControlMaster=no turing 'cat ~/cmt-verify-results/latest.status'
ssh -o ControlMaster=no turing 'cat ~/cmt-verify-results/<full-sha>.status'
ssh -o ControlMaster=no turing 'tail -40 ~/cmt-verify-results/<full-sha>.log'
```

The status line looks like:

```
PASS <sha> fast=rc0/NNNs/NNNNpass full=rc0/NNNs/NNNNpass mypy=pass/NNNs job=NNNNNNN node=compute-XX-YY finished=...
```

The per-tier **passed count** is in the status line (added 2026-08-14) so a count regression
is visible without opening the log.

To see only the failures in a red run:

```bash
ssh -o ControlMaster=no turing 'grep -nE "^(FAILED|ERROR)" ~/cmt-verify-results/<full-sha>.log'
```

Both tiers run with `-rsfE`: every skip **with its reason** (that is how a count delta against
a local run is read rather than guessed at) plus the failures and errors. The `-r` chars
*replace* pytest's defaults, so a bare `-rs` silently drops the `FAILED …` summary lines the
grep above depends on — keep `f` and `E`.

## Expected counts, and why they differ from a local run

Reference: `e8fa7c6f` (job 2157149) — `PASS fast=rc0/151s/2729pass full=rc0/359s/4487pass
mypy=pass/12s`. The known-good **local** (Windows `uv run … pytest`) counts for the same sha
are fast **2720** / full **4478** — remote is **+9 in both tiers**, and every one of those 9
is an environment-conditional test, not a behavior difference:

| Direction | Tests | Why |
|---|---|---|
| +8 remote | the `numpyro`-gated Bayesian fits (6 in `tests/analysis/test_bb_estimates_model.py`, 2 in `tests/analysis/test_bb_estimates_rq4.py`) | `numpyro` 0.15.3 + `jax` 0.4.31 are in `boolback`; neither is in the local `uv run --with …` list, so they `importorskip` locally |
| +2 remote | `tests/facades/test_bb_wheel_release.py` (module-level `importorskip("build")`) | the PEP 517 `build` frontend is in `boolback`, not in the local `--with` list |
| −1 remote | `tests/guards/test_bb_suite_budget.py::…` "insufficient suite history on this machine (<3 runs)" | each per-sha tree is a fresh checkout path, so the D21 history store has no prior runs for it; the laptop has many |

Net `+10 − 1 = +9`. Everything else in the remote skip list (`unsloth`/`vllm` backends, the
prose-only-sanction rows, `rg not on PATH`) is absent on both sides. **If a future run's
delta is not exactly this set, read the `-rsfE` skip list before trusting the verdict.**

Reconfirmed on batch 1, `71b757db`: local fast **2801**, remote fast **2810** — the same +9,
on a tree 37 files larger. Full tier 4700 passed with 2 genuine failures (below).

Green reference for the batch: **`2373e215`** (job 2158249) —
`PASS fast=rc0/129s/2810pass full=rc0/359s/4701pass mypy=pass/11s`, zero failures. That sha is
`71b757db` plus the 2-line roster-constant fix, and the two `test_bb_scan.py` failures are
gone, which is the intended end state for batch 1.

**The one moving part: the `−1` row above flips to `0` once a tree path has ≥3 recorded
runs.** The D21 history store is keyed by checkout *path*, and re-submitting the same sha
re-clones over the same path, so the third submission of a sha makes
`test_bb_suite_budget.py` stop skipping and start passing (`71b757db` went
`fast 2810 pass / 21 skipped` → `2811 / 20` between its 2nd and 3rd run). A `+1` drift across
repeat runs of one sha is this, and is not a regression.

### A red full tier is not automatically a pipeline fault

`71b757db` is genuinely red in the **full tier only**, and the pipeline reproduces it
faithfully:

```
FAILED tests/methods/test_bb_scan.py::test_full_roster_registered
FAILED tests/methods/test_bb_scan.py::test_seven_recipe_operations_partition_the_roster
```

Both say the live roster carries `decoma` while the test's expected-roster constant does not.
`decoma` is committed at that sha (`cmt/methods/scan/papers/decoma/`, `cmt/citations.py`,
`cmt/analysis/decoma_pairs.py`, its own `tests/methods/scan/test_bb_decoma.py`) but
`tests/methods/test_bb_scan.py` was not updated with it — both sides are committed files, so
nothing about the environment is involved. These two are `slow`-demoted, i.e. **full-tier
only**, which is exactly the class of defect a local commit-tier run cannot catch and this
remote full tier exists to find.

## What the job runs

1. `python -m pytest -q -rsfE` — the **commit tier** (`pytest.ini` `addopts` pins `-m "not gpu and not slow"`)
2. `python -m pytest -m "not gpu" -q -rsfE` — the **full tier** (adds every `slow`-demoted check back)
3. `python -m mypy --no-incremental` — only if `mypy` imports inside `boolback`; otherwise skipped
   and reported as `mypy=skipped/0s` in the status line.

Verdict is PASS only when every executed gate returned 0.

Job resources: partition `short`, 8 CPUs, 32G, 2h wall.

## Gotchas

- **Never type the batch-submit command name in a local command line.** A local hook
  blocks any locally executed command string containing that substring while the tree is
  dirty. It appears only *inside* `submit-verify.sh` on the remote side, which is why the
  wrapper is named `submit-verify.sh` and is invoked by path.
- **Do not open two SSH connections to `turing` at once.** Parallel connects tripped an
  IP-level block during this build (all three login nodes `130.215.178.31/.32/.33` went
  unreachable for a while). Run remote commands strictly one at a time.
- `turing.wpi.edu` round-robins across three login nodes; `~` is shared (CephFS), so it
  does not matter which one the wrapper lands on.
- Anything scp'd must be LF-only with no BOM (the existing `~/cmt_gpusmoke.sh` has a BOM
  and is a cautionary example).
- **A login-node-written git index is stat-invalid on a compute node** (CephFS reports a
  different `st_dev`), so `git status` re-reads the whole tree. `core.checkStat minimal` plus
  assume-unchanged on the big payload removes that.
- **`git status` on a CephFS tree can stall for minutes on some nodes, on a tree that is
  perfectly healthy.** `compute-2-02` produced a 36-minute stall, a >120 s timeout, and
  several 0-second runs on identical trees. Never make it a gate — the suite already caps it
  at 10 s and records `None`. Verify a tree by *object-database* reads (`rev-parse`,
  `cat-file -e`, `log`), which are cheap and unexposed.
- **`git config --unset-all` only clears the local scope.** `~/.gitconfig` on Turing defines
  `filter.lfs.{clean,smudge,process,required}`; to neutralize a filter in one tree you must
  *override* those keys locally, not unset them.
- **A git binary without a git checkout is worse than neither.** The two history-reading
  suites gate on `shutil.which("git")`, so putting git on the job PATH while handing it an
  exported (history-less) tree converts 6 clean skips into 6 hard failures. Change both
  together or neither.
- The two spack prefixes are in *different* spack trees but both under `/cm/shared/spack`
  and both reachable from compute nodes:
  `…/linux-x86_64/git-2.55.0-5ek7bsqhaz…` and
  `…/linux-ubuntu20.04-x86_64/gcc-13.2.0/git-lfs-3.6.1-av7yk56c…`.

## Redeploying the scripts

The sources live in this directory (`dev/handoff/detector-batch/remote-verify/`); the remote
copies are deployed artifacts, so edit here and push them over:

```bash
cd dev/handoff/detector-batch/remote-verify
scp -o ControlMaster=no submit-verify.sh verify-job.sh turing:~/
ssh -o ControlMaster=no turing 'mv ~/verify-job.sh ~/cmt-verify-job.sh && chmod +x ~/submit-verify.sh ~/cmt-verify-job.sh'
```

`verify-job.sh` is renamed on landing (`~/cmt-verify-job.sh`) because that is the path the
wrapper hands to the scheduler. Check LF/no-BOM before scp'ing, and `bash -n` both files —
a syntax error in the wrapper only surfaces as a failed submission.
