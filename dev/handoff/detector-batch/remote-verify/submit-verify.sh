#!/bin/bash
# submit-verify.sh <sha-or-branch>
#
# Login-node wrapper for the ComplexMultiTrigger CPU verification job.
# ALL NETWORK git work happens HERE (compute nodes have no system git and no route to
# GitHub): fetch, resolve the requested ref, and materialize a per-sha source tree.
#
# The tree is a REAL detached git checkout, not a `git archive` export. Two suites read
# the repo's OWN HISTORY through git at test time and a history-less export fails them:
#   * tests/methods/test_bb_defense_rewrite_equiv.py -- `git show baebedf:<path>`
#     re-materializes the pre-rewrite originals of cleangen / w2sdefense.
#   * tests/faults/test_bb_witness_gate.py -- `git log --diff-filter=A -- tests` supplies
#     the born-with-witnesses add dates.
# Both SKIP only when the git BINARY is absent; with git on PATH and no .git they FAIL.
#
# The clone is `--local`, so the ~166 MiB pack is HARDLINKED, not copied, and git objects
# are immutable -- a later fetch/gc/repack in $REPO cannot corrupt an already-made tree.
# Each sha still gets its own directory that no later submission mutates, so the
# no-submit-race property is unchanged.

set -euo pipefail

REF="${1:-}"
if [ -z "$REF" ]; then
  echo "usage: submit-verify.sh <sha-or-branch>" >&2
  exit 2
fi

REPO="$HOME/cmt-verify"
TREES="$HOME/cmt-verify-trees"
RES="$HOME/cmt-verify-results"
JOBSCRIPT="$HOME/cmt-verify-job.sh"

# spack git-lfs 3.6.1 (module git-lfs/3.6.1/av7yk56)
LFS_BIN="/cm/shared/spack/opt/spack/linux-ubuntu20.04-x86_64/gcc-13.2.0/git-lfs-3.6.1-av7yk56c6ox5hrvhuivmqu2paza6lxkx/bin/git-lfs"

export PATH="/cm/shared/apps/slurm/current/bin:$PATH"
export PATH="$(dirname "$LFS_BIN"):$PATH"

[ -d "$REPO/.git" ] || { echo "ERROR: no clone at $REPO" >&2; exit 2; }
[ -f "$JOBSCRIPT" ] || { echo "ERROR: no job script at $JOBSCRIPT" >&2; exit 2; }
[ -x "$LFS_BIN" ] || { echo "ERROR: git-lfs not executable at $LFS_BIN" >&2; exit 2; }

cd "$REPO"
echo "[submit-verify] fetching origin ..."
git fetch --prune --tags --quiet origin

SHA="$(git rev-parse --verify --quiet "${REF}^{commit}" || true)"
if [ -z "$SHA" ]; then
  SHA="$(git rev-parse --verify --quiet "origin/${REF}^{commit}" || true)"
fi
if [ -z "$SHA" ]; then
  echo "ERROR: ref '$REF' not found in $REPO (tried '$REF' and 'origin/$REF')." >&2
  echo "       Is it pushed to origin?" >&2
  exit 3
fi

echo "[submit-verify] ref '$REF' -> $SHA"
git --no-pager log -1 --format='[submit-verify] subject: %s%n[submit-verify] date   : %ci' "$SHA"

# The LFS payload referenced at $SHA must be in the local object store BEFORE the tree's
# checkout smudges it: the tree's origin is a local path, so the tree itself has no
# network route to the LFS endpoint. This is the only network step LFS gets.
git lfs install --local >/dev/null
echo "[submit-verify] fetching LFS objects for $SHA ..."
git lfs fetch origin "$SHA"

mkdir -p "$RES" "$TREES"

TREE="$TREES/$SHA"
rm -rf "$TREE"
echo "[submit-verify] cloning tree -> $TREE"
git clone --quiet --local --no-checkout "$REPO" "$TREE"

# LFS wiring for the tree, BEFORE the checkout that smudges:
#  * lfs.storage -> the shared, already-fetched object store in $REPO. No 72 MiB copy per
#    tree, and the dependency is transient: once checked out the working tree holds the
#    real bytes and never consults the store again.
#  * the filter commands are pinned to the ABSOLUTE git-lfs path, per the .gitattributes
#    large-file policy (rule 3): a bare `git-lfs` in the filter aborts every checkout
#    wherever git-lfs is not on PATH -- which is exactly the compute node this job runs on.
git -C "$TREE" config lfs.storage "$REPO/.git/lfs"
git -C "$TREE" config filter.lfs.clean "$LFS_BIN clean -- %f"
git -C "$TREE" config filter.lfs.smudge "$LFS_BIN smudge -- %f"
git -C "$TREE" config filter.lfs.process "$LFS_BIN filter-process"
git -C "$TREE" config filter.lfs.required true

git -C "$TREE" -c advice.detachedHead=false checkout --detach --quiet "$SHA"

GOT="$(git -C "$TREE" rev-parse HEAD)"
[ "$GOT" = "$SHA" ] || { echo "ERROR: tree HEAD is $GOT, expected $SHA" >&2; exit 4; }

# every LFS payload must be REAL bytes in the tree, never an unsmudged pointer
LFS_PATHS="$(git -C "$TREE" lfs ls-files -n)"
# process substitution, NOT a pipe: a piped `while` runs in a subshell where `exit 4` only
# kills the subshell and the script sails on past a failed check.
while read -r f; do
  [ -n "$f" ] || continue
  if [ ! -s "$TREE/$f" ]; then
    echo "ERROR: LFS payload $f is missing or empty in the tree" >&2
    exit 4
  fi
  # read the head into a variable rather than piping into `grep -q`: under `pipefail` an
  # early-exiting grep SIGPIPEs head, and the non-zero pipeline would read as "no pointer".
  HEAD200="$(head -c 200 "$TREE/$f" | tr -dc '[:print:]')"
  case "$HEAD200" in
    *git-lfs.github.com/spec*)
      echo "ERROR: LFS payload $f is an UNSMUDGED POINTER in the tree" >&2
      exit 4
      ;;
  esac
  echo "[submit-verify] lfs ok : $f ($(du -h "$TREE/$f" | cut -f1))"
done < <(printf '%s\n' "$LFS_PATHS")

# ---- make `git status` cheap, now that the payload is real bytes in the working tree -----
# THE STALL (job 2157885: `git status --porcelain` blocked 36 min in `wait_woken`). git
# stores a stat cache (dev/inode/ctime/mtime/size) in .git/index at checkout. The tree is
# written on a LOGIN node and read on a COMPUTE node, where CephFS reports a DIFFERENT
# st_dev (measured: idx dev=51 vs fs dev=55) -- so every path looks stat-dirty and
# `git status` re-reads the whole tree, including the 72 MiB payload, through whatever
# filter is configured.
#
# NOTE ON THE DIAGNOSIS: the LFS filter was the first suspect, but job 2158189 later hung
# with the filter fully neutralized, and both trees then ran `git status` in 0s on another
# node. So the filter is not the mechanism -- a transient CephFS metadata/read stall on a
# busy node is, and the re-read is what exposes the job to it. The cuts below are still
# exactly right: they stop the spurious re-read, which is the exposure. What was WRONG was
# treating a slow `git status` as fatal in the job; see verify-job.sh.
#
# Three independent cuts, all applied HERE, where there is a working git-lfs environment:
#  1. core.checkStat=minimal -- compare mtime+size only, ignoring dev/inode/ctime/uid/gid,
#     so a tree written on one node and read on another is not spuriously dirty at all.
#  2. assume-unchanged on every LFS path -- git never re-reads the 72 MiB payload, so the
#     single most expensive CephFS read is off the table regardless of node health.
#  3. the filter is neutralized (and lfs.storage unset): after checkout the working tree
#     needs no filter, so no git command on a compute node can spawn git-lfs at all -- nor
#     contend on $REPO's shared LFS lock.
git -C "$TREE" config core.checkStat minimal

if [ -z "$LFS_PATHS" ]; then
  echo "[submit-verify] WARNING: 'git lfs ls-files' listed NO payloads at $SHA." >&2
  echo "[submit-verify]          If .gitattributes still routes function_sets/**/*.npy to" >&2
  echo "[submit-verify]          LFS, the payload check above verified NOTHING." >&2
fi

while read -r f; do
  [ -n "$f" ] || continue
  git -C "$TREE" update-index --assume-unchanged -- "$f"
  # ASSERT the bit landed: `ls-files -v` tags an assume-unchanged path with a LOWERCASE
  # letter. update-index is silent on a no-op, so without this the cut can go missing unseen.
  FLAG="$(git -C "$TREE" ls-files -v -- "$f" | cut -c1)"
  case "$FLAG" in
    [a-z]) echo "[submit-verify] assume-unchanged: $f (flag '$FLAG')" ;;
    *) echo "ERROR: assume-unchanged did not take on $f (ls-files flag '$FLAG')" >&2; exit 4 ;;
  esac
done < <(printf '%s\n' "$LFS_PATHS")
git -C "$TREE" config --unset-all lfs.storage 2>/dev/null || true
# NOT `--unset-all filter.lfs.*`: that only clears the LOCAL scope, while ~/.gitconfig also
# defines filter.lfs.{clean,smudge,process,required} with a bare `git-lfs` -- so unsetting
# locally leaves the GLOBAL driver in force (job 2158027 reported `lfsfilter: 4 key(s)`
# after a "successful" unset). Override in the tree's local scope instead, where local wins:
# an empty `process` makes git skip the long-running-filter path entirely, and `cat` can
# never hang. Nothing ever runs them anyway -- the payload is assume-unchanged.
git -C "$TREE" config filter.lfs.clean cat
git -C "$TREE" config filter.lfs.smudge cat
git -C "$TREE" config filter.lfs.process ""
git -C "$TREE" config filter.lfs.required false

EFF_PROC="$(git -C "$TREE" config --get filter.lfs.process || true)"
if [ -n "$EFF_PROC" ]; then
  echo "ERROR: filter.lfs.process is still armed in $TREE: '$EFF_PROC'" >&2
  echo "       a compute node would spawn git-lfs and can hang on its pipe" >&2
  exit 4
fi
echo "[submit-verify] lfs filter disarmed (process empty, clean/smudge=cat); core.checkStat=minimal"

# ---- the tree must satisfy every git-borne test precondition, or we do not queue --------
# Run these AFTER the disarm, so they exercise exactly the config the compute node will see.
# `timeout` is the point: a hang here costs seconds on a login node, never job wall clock.
#
# The `git status` preflight gets a 30s budget and ONE retry. The retry is not superstition:
# `git status` walks the whole worktree, so it is the one call exposed to a transient CephFS
# metadata stall, and a first-call miss right after writing a 72 MiB payload is expected --
# it also warms the index. A tree that cannot manage it twice is not queued.
DIRT=""
STATUS_OK=0
for attempt in 1 2; do
  T0=$(date +%s)
  if DIRT="$(timeout 30 git -C "$TREE" status --porcelain)"; then
    echo "[submit-verify] preflight: git status ok in $(($(date +%s) - T0))s (attempt $attempt)"
    STATUS_OK=1
    break
  fi
  echo "[submit-verify] preflight: git status exceeded 30s (attempt $attempt)" >&2
done
if [ "$STATUS_OK" -ne 1 ]; then
  echo "ERROR: 'git status' exceeded 30s twice in $TREE -- refusing to queue." >&2
  echo "       The tree is suspect (or this login node's CephFS is stalling); re-run the" >&2
  echo "       wrapper. Note the JOB treats a slow git status as advisory, so this gate is" >&2
  echo "       the strict one on purpose: it is cheap here and free to retry." >&2
  exit 4
fi
if [ -n "$DIRT" ]; then
  echo "ERROR: freshly checked-out tree is dirty:" >&2
  printf '%s\n' "$DIRT" | head -20 >&2
  exit 4
fi

# test_bb_defense_rewrite_equiv pins the pre-rewrite originals to this commit; catching an
# unresolvable pin HERE beats 5 red tests on the node 10 minutes later.
ORIGINAL_REF=baebedf
timeout 60 git -C "$TREE" cat-file -e "${ORIGINAL_REF}:cmt/methods/defenses/cleangen/defense.py" 2>/dev/null || {
  echo "ERROR: the tree cannot resolve ${ORIGINAL_REF}:cmt/methods/defenses/cleangen/defense.py" >&2
  echo "       (the rewrite-equiv originals pin -- history is incomplete in $TREE)" >&2
  exit 4
}

# the witness gate's own read, timed the same way (it walks the whole `tests` add-log)
timeout 120 git -C "$TREE" log --no-renames --diff-filter=A --format='%x01%as' --name-only -- tests >/dev/null || {
  echo "ERROR: the witness gate's 'git log' read failed or timed out in $TREE" >&2
  exit 4
}

echo "[submit-verify] tree ready: detached at $SHA, clean, history + LFS intact, no filter"

# keep only the 5 most recent trees
{ ls -1dt "$TREES"/* 2>/dev/null || true; } | tail -n +6 | while read -r old; do
  echo "[submit-verify] pruning old tree $old"
  rm -rf "$old"
done

rm -f "$RES/$SHA.status"

JOBID="$(sbatch --parsable \
  --export=ALL,VERIFY_SHA="$SHA",VERIFY_TREE="$TREE" \
  "$JOBSCRIPT")"

echo "[submit-verify] JOBID=$JOBID"
echo "[submit-verify] log    : $RES/$SHA.log"
echo "[submit-verify] status : $RES/$SHA.status"
echo "$JOBID"
