# Turing — operating CMT on the GPU cluster

## Orientation

Turing is WPI's GPU cluster, where every CMT fleet runs: a CephFS home, SLURM, and three login
nodes (login-01/02/03). This file is scoped operating knowledge for any command run there, reached
from the root `AGENTS.md`; the campaign controller's procedure is in `cmt/sweep/AGENTS.md`, and
repo-wide orders are in the root `AGENTS.md` and are not restated here.

## Standing orders

- While iterating on bug fixes to a running job, monitor it at a faster cadence than the steady-state check (Tom preference).
- Prefix every non-interactive remote command with `export PATH=/cm/shared/apps/slurm/current/bin:$PATH;`: a non-interactive `ssh turing` (even `bash -lc`) has no slurm CLI on PATH, and an empty `squeue` then reads as a dead fleet (D14).
- Never `du` the output tree: it hangs the login node's CephFS metadata server. Read sizes with `getfattr -n ceph.dir.rbytes` or the per-node `done.json` scans (D14).
- Set `VLLM_CACHE_ROOT=/tmp` for vLLM: its torch.compile cache writes millions of files and exhausts the CephFS inode quota (a silent `Errno 122`). Diagnose with `getfattr -n ceph.quota.max_files`; purge the cache to recover (D14).
- A GPU sbatch sources `./activate.sh`, not only `conda activate boolback`: `module` is undefined in a batch shell, so CUDA_HOME stays unset and deepspeed dies with MissingCUDAException. Copy the campaign worker template, and fail loud if CUDA_HOME is unset (D14).
- Run anything beyond a bare command as a script: write it locally, `scp` it to `turing:~/`, run `bash ~/name.sh`. Two shells eat the inner quotes of an inline ssh command, and PowerShell expands `$( )` locally, strips inner quotes, and truncates ssh output piped through `Select-Object` / `Select-String` (D14).

## Gotchas

- `systemd --user` state is per login node (`/run/user/<uid>`) and `ssh turing` round-robins the three, so `systemctl --user is-active` reads inactive on a node not hosting the unit, and `systemctl --user show` returns stub defaults that read as a clean exit. The fleet restart scripts open with `scancel`, so acting on that reading kills healthy workers. Liveness is worker replenishment: cancel the workers, never the controller, and watch the pool refill within about 30 s.
- The output root is `~/booleanbackdoors/cmt-output` (`ClusterConfig.cmt_output`); `~/booleanbackdoors/ComplexMultiTrigger` on `master` is the checkout `tools/cmt-accept.sbatch` names; the other `~/cmt-*` checkouts are per-campaign scratch on feature branches.
- The 15 TiB CephFS quota covers all of `/home/ntheffernan`, so archiving inside it reclaims nothing; `/scratch/ntheffernan` is a separate 20 TiB scope for scratch output roots.
- git-lfs is absent cluster-wide, so `git lfs pull` cannot repair a checkout. Clone with `git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false clone`, copy `function_sets/**/*.npy` from an existing checkout, and `git update-index --skip-worktree` it; prefer a text function set for anything the cluster reads. Compute nodes have no `git` binary.
- An `sbatch --wrap` body runs under `/bin/sh`, which is dash here, where `source` is not a builtin: use a `#!/bin/bash` script, a `bash -lc` body, or POSIX `.`. For a September measurement, name the stage interpreter explicitly (`CMT_PY_TRAIN`), end the body with a nonzero `exit` if any stage failed, and in a fresh checkout copy a parent pool's bytes and provenance sidecar from the checkout that built them, checked against `resolved_pin()`.
