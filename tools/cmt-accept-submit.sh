#!/bin/bash
# Submit the CPU acceptance job from a Turing LOGIN node.
#
# Why this wrapper exists: `git` is installed on the login nodes but NOT on the compute nodes, so
# the dirty-tree check — which needs a real diff — can only run here. The sbatch script recovers the
# sha itself by reading .git directly (no git binary needed), but it cannot verify cleanliness, so
# it refuses to pass unless CMT_ACCEPT_CLEAN says this check ran. That refusal is deliberate: an
# earlier version computed `tracked_dirt` from `wc -l` of nothing and reported a false green.
#
#   bash tools/cmt-accept-submit.sh                       # the transition checkout
#   CMT_ACCEPT_REPO=/path/to/checkout bash tools/cmt-accept-submit.sh
set -uo pipefail

REPO="${CMT_ACCEPT_REPO:-/scratch/ntheffernan/cmt-transition}"
export PATH=/cm/shared/apps/slurm/current/bin:$PATH

if [ ! -d "$REPO/.git" ]; then
  echo "FATAL: not a git checkout: $REPO" >&2
  exit 2
fi
if ! command -v git >/dev/null 2>&1; then
  echo "FATAL: git is unavailable on THIS node too — run this from a login node" >&2
  exit 2
fi

cd "$REPO" || exit 2
sha="$(git rev-parse HEAD)"
branch="$(git rev-parse --abbrev-ref HEAD)"
dirt="$(git status --porcelain --untracked-files=no | wc -l)"

echo "repo   : $REPO"
echo "sha    : $sha"
echo "branch : $branch"
echo "dirt   : $dirt"

if [ "$dirt" -ne 0 ]; then
  echo "FATAL: tree is dirty — provenance records git_sha only, so the run would be unattributable" >&2
  git status --short >&2
  exit 3
fi

# CMT_ACCEPT_CLEAN is the assertion that the check above actually ran. The job fails closed without it.
sbatch --chdir="$(dirname "$REPO")" \
       --export=ALL,CMT_ACCEPT_REPO="$REPO",CMT_ACCEPT_CLEAN=1 \
       "$REPO/tools/cmt-accept.sbatch"
