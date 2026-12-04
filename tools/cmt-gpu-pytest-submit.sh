#!/bin/bash
# Submit a GPU pytest job (a slice run) from a Turing LOGIN node.
#
# Why this wrapper exists (same reason as tools/cmt-accept-submit.sh): `git` is installed on the
# login nodes but NOT on the compute nodes, so the dirty-tree check — which needs a real diff —
# can only run here. tools/cmt-gpu-pytest.sbatch recovers the sha itself by reading .git directly
# (no git binary needed), but it cannot verify cleanliness, so it refuses to pass unless
# CMT_ACCEPT_CLEAN says this check ran. That refusal is deliberate: an earlier cmt-accept version
# computed `tracked_dirt` from `wc -l` of nothing and reported a false green.
#
#   bash tools/cmt-gpu-pytest-submit.sh tests/pipeline/test_bb_gpu_word_insert_plant.py   # slice A
#   bash tools/cmt-gpu-pytest-submit.sh "tests/pipeline/test_bb_gpu_metabackdoor_plant.py \
#        tests/pipeline/test_bb_gpu_aspirer_plant.py"                                     # several
#   CMT_GPU_REPO=/path/to/checkout bash tools/cmt-gpu-pytest-submit.sh <target...>
#
# All positional args join into $CMT_GPU_PYTEST_TARGET, so one script serves all 13 plant tests
# (any pytest node id works, e.g. file::test). The production checkout stays PINNED for the whole
# transition (TRANSITION.md §6.3 item 4) — the default repo is the /scratch transition checkout,
# and slice runs must never target production.
set -uo pipefail

REPO="${CMT_GPU_REPO:-/scratch/ntheffernan/cmt-transition}"
export PATH=/cm/shared/apps/slurm/current/bin:$PATH

if [ "$#" -lt 1 ]; then
  echo "usage: bash tools/cmt-gpu-pytest-submit.sh <pytest-target> [<pytest-target> ...]" >&2
  echo "  e.g. bash tools/cmt-gpu-pytest-submit.sh tests/pipeline/test_bb_gpu_word_insert_plant.py" >&2
  exit 2
fi
TARGET="$*"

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
echo "target : $TARGET"

if [ "$dirt" -ne 0 ]; then
  echo "FATAL: tree is dirty — provenance records git_sha only, so the run would be unattributable" >&2
  git status --short >&2
  exit 3
fi

# CMT_ACCEPT_CLEAN is the assertion that the check above actually ran; the job fails closed
# without it. --export=ALL also passes CMT_OUTPUT / CMT_REFERENCE_CACHE / CMT_WIKITOM_ROOT through
# from this login shell when set.
sbatch --chdir="$(dirname "$REPO")" \
       --export=ALL,CMT_GPU_REPO="$REPO",CMT_GPU_PYTEST_TARGET="$TARGET",CMT_ACCEPT_CLEAN=1 \
       "$REPO/tools/cmt-gpu-pytest.sbatch"
