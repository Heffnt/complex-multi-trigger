#!/bin/bash
#SBATCH --job-name=cmt-verify
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/ntheffernan/cmt-verify-results/slurm-%j.out

# CPU verification job for ComplexMultiTrigger.
#
# There is NO SYSTEM GIT on compute nodes, but the suite genuinely needs one: three test
# files shell out to git.
#   * tests/guards/test_bb_steering_hooks.py builds throwaway temp repos in its fixtures
#     (without a git binary all 55 of them ERROR at setup);
#   * tests/methods/test_bb_defense_rewrite_equiv.py runs `git show baebedf:<path>` and
#   * tests/faults/test_bb_witness_gate.py runs `git log --diff-filter=A -- tests`
#     against THE TREE ITSELF -- so the tree must be a real checkout with history, which
#     is what submit-verify.sh now materializes (a `git clone --local` + detached
#     checkout, not a `git archive` export).
# The spack git below is the binary all three use. NO NETWORK git happens here: every
# fetch (objects and LFS) already happened login-side before this job was queued.

set -u

# spack git 2.55.0 on shared storage -- reachable from compute nodes.
export PATH="/cm/shared/spack/opt/spack/linux-x86_64/git-2.55.0-5ek7bsqhazfu377zpedqiyuj3wodrhkq/bin:$PATH"

# git-lfs is DELIBERATELY removed from this PATH. The payload is already smudged into the
# working tree and the tree's LFS filter is disarmed login-side, so nothing here needs it --
# and should some future path try to invoke a filter anyway, a missing binary fails fast
# instead of hanging git on a dead filter pipe, which is how job 2157885 burned 36 minutes.
# It has to be STRIPPED, not merely left unset: the wrapper puts it on PATH for the checkout
# and `--export=ALL` hands that PATH straight to this job.
PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v 'git-lfs-3\.6\.1' | paste -sd: -)"
export PATH

# Never take .git/index.lock for a read-only query: every git call in this job and in the
# suite is read-only, and on shared storage that lock is a stall waiting to happen.
export GIT_OPTIONAL_LOCKS=0

SHA="${VERIFY_SHA:-unknown}"
TREE="${VERIFY_TREE:-$HOME/cmt-verify-trees/$SHA}"
RES="$HOME/cmt-verify-results"
LOG="$RES/$SHA.log"
STATUS="$RES/$SHA.status"

mkdir -p "$RES"

exec > "$LOG" 2>&1

echo "=== cmt-verify ==="
echo "sha      : $SHA"
echo "tree     : $TREE"
echo "node     : $(hostname)"
echo "job      : ${SLURM_JOB_ID:-none}"
echo "cpus     : ${SLURM_CPUS_PER_TASK:-?}"
echo "started  : $(date -Is)"
echo

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate boolback || { echo "FATAL: conda activate boolback failed"; echo "FAIL $SHA env: conda activate failed" > "$STATUS"; exit 1; }

cd "$TREE" || { echo "FATAL: no tree at $TREE"; echo "FAIL $SHA env: missing tree $TREE" > "$STATUS"; exit 1; }

# The tree being a REAL checkout is a hard precondition, not a nicety: with a git binary on
# PATH the two history-reading suites stop skipping and start failing if .git is absent.
if [ ! -d "$TREE/.git" ]; then
  echo "FATAL: $TREE is not a git checkout (git-borne suites would fail, not skip)."
  echo "FAIL $SHA env: tree is not a git checkout" > "$STATUS"
  exit 1
fi

export PYTHONPATH=.
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1

echo "python   : $(which python)  $(python -V 2>&1)"
echo "git      : $(which git)  $(git --version 2>&1)"
echo "git-lfs  : $(which git-lfs 2>/dev/null || echo '(not on PATH -- intentional)')"
# HEAD is a HARD gate: a tree at the wrong commit silently verifies the wrong code.
GOT_HEAD="$(timeout 60 git rev-parse HEAD 2>&1)"
echo "HEAD     : $GOT_HEAD"
if [ "$GOT_HEAD" != "$SHA" ] && [ "$SHA" != "unknown" ]; then
  echo "FATAL: tree HEAD is '$GOT_HEAD', expected '$SHA'."
  echo "FAIL $SHA env: tree HEAD != requested sha" > "$STATUS"
  ln -sfn "$LOG" "$RES/latest.log"; ln -sfn "$STATUS" "$RES/latest.status"
  exit 1
fi

# `git status` is ADVISORY here -- deliberately NOT a gate. It walks the whole worktree, so
# it is the one git call exposed to a transient CephFS metadata stall on a busy node, and it
# was the false FAIL that killed job 2158189 on a tree later proven healthy (rc=0 in 0s on
# another node, all cuts armed). Nothing in the suite needs it to succeed:
# cmt/artifact_tree/tree.py::_git_dirty() caps it at timeout=10.0 and catches
# SubprocessError -> None, and tests/core/test_bb_run_provenance.py accepts "a bool or None".
# The gates that DO matter (HEAD above, the object-DB reads below) are cheap and unexposed.
DIRTY_OUT="$(timeout 20 git status --porcelain 2>&1)"
DIRTY_RC=$?
if [ "$DIRTY_RC" -eq 0 ]; then
  echo "dirty    : $(printf '%s' "$DIRTY_OUT" | grep -c .) path(s)"
elif [ "$DIRTY_RC" -eq 124 ]; then
  echo "dirty    : (unavailable -- 'git status' exceeded 20s on this node; ADVISORY, not a gate."
  echo "            the suite's own _git_dirty caps at 10s and records None. continuing.)"
else
  echo "dirty    : (unavailable -- 'git status' rc=$DIRTY_RC; ADVISORY, continuing)"
  printf '%s\n' "$DIRTY_OUT" | head -5 | sed 's/^/            /'
fi
echo "lfsfilter: process='$(git config --get filter.lfs.process 2>/dev/null)' clean='$(git config --get filter.lfs.clean 2>/dev/null)' required=$(git config --get filter.lfs.required 2>/dev/null) (empty process = disarmed)"
echo "checkStat: $(git config --get core.checkStat 2>/dev/null || echo '(unset)')"
# The originals pin IS a hard gate, and a cheap one: an object-DB read, not a worktree walk,
# so it is not exposed to the stall above. Failing here beats 5 cryptic rewrite-equiv reds.
if timeout 60 git cat-file -e baebedf:cmt/methods/defenses/cleangen/defense.py 2>/dev/null; then
  echo "originals: baebedf pin resolvable"
else
  echo "originals: MISSING"
  echo "FATAL: the tree cannot resolve baebedf:cmt/methods/defenses/cleangen/defense.py --"
  echo "  tests/methods/test_bb_defense_rewrite_equiv.py re-materializes its originals from it."
  echo "FAIL $SHA env: baebedf originals pin unresolvable in the tree" > "$STATUS"
  ln -sfn "$LOG" "$RES/latest.log"; ln -sfn "$STATUS" "$RES/latest.status"
  exit 1
fi
echo

# `-rsfE` lists every skip WITH ITS REASON (so an environment-conditional count delta against
# a local run is readable straight out of the log) alongside the failures and errors. The
# chars REPLACE pytest's default set, so a bare `-rs` silently drops the `FAILED ...` summary
# lines that `grep -nE "^(FAILED|ERROR)"` depends on -- `f` and `E` must be spelled out.

# ---------------------------------------------------------------- fast tier
echo "================ FAST TIER: python -m pytest -q ================"
T0=$(date +%s)
python -m pytest -q -rsfE
FAST_RC=$?
T1=$(date +%s)
FAST_SECS=$((T1 - T0))
echo "--- fast tier rc=$FAST_RC in ${FAST_SECS}s ---"
echo

# ---------------------------------------------------------------- full tier
echo "================ FULL TIER: python -m pytest -m \"not gpu\" -q ================"
T2=$(date +%s)
python -m pytest -m "not gpu" -q -rsfE
FULL_RC=$?
T3=$(date +%s)
FULL_SECS=$((T3 - T2))
echo "--- full tier rc=$FULL_RC in ${FULL_SECS}s ---"
echo

# ---------------------------------------------------------------- mypy gate
MYPY_RC=0
MYPY_SECS=0
MYPY_STATE="skipped"
if python -c "import mypy" >/dev/null 2>&1; then
  echo "================ MYPY: python -m mypy --no-incremental ================"
  T4=$(date +%s)
  python -m mypy --no-incremental
  MYPY_RC=$?
  T5=$(date +%s)
  MYPY_SECS=$((T5 - T4))
  if [ "$MYPY_RC" -eq 0 ]; then MYPY_STATE="pass"; else MYPY_STATE="FAIL"; fi
  echo "--- mypy rc=$MYPY_RC in ${MYPY_SECS}s ---"
else
  echo "================ MYPY: not installed in boolback -- skipped ================"
fi
echo

# ---------------------------------------------------------------- verdict
if [ "$FAST_RC" -eq 0 ] && [ "$FULL_RC" -eq 0 ] && [ "$MYPY_RC" -eq 0 ]; then
  VERDICT=PASS
else
  VERDICT=FAIL
fi

FAST_N="$(grep -oE '[0-9]+ passed' "$LOG" | sed -n 1p | grep -oE '^[0-9]+')"
FULL_N="$(grep -oE '[0-9]+ passed' "$LOG" | sed -n 2p | grep -oE '^[0-9]+')"

SUMMARY="$VERDICT $SHA fast=rc$FAST_RC/${FAST_SECS}s/${FAST_N:-?}pass full=rc$FULL_RC/${FULL_SECS}s/${FULL_N:-?}pass mypy=$MYPY_STATE/${MYPY_SECS}s job=${SLURM_JOB_ID:-none} node=$(hostname) finished=$(date -Is)"
echo "$SUMMARY" > "$STATUS"
echo "=== $SUMMARY ==="

ln -sfn "$LOG" "$RES/latest.log"
ln -sfn "$STATUS" "$RES/latest.status"

[ "$VERDICT" = PASS ] && exit 0 || exit 1
