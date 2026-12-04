#!/bin/bash
# CPU acceptance on Turing — the standing merge gate while CI is down.
#
# This runs EXACTLY CI's `test` job (pytest -m "not gpu" + mypy --no-incremental) on a compute
# node. It is NOT GPU coverage: there is no --gres line here, deliberately. A plant run needs the
# generated campaign-worker template (--gres=gpu:1 --mem=62G), not this file. See TRANSITION.md §6.3
# item 5 and the `ci-actions-outage` ledger entry.
#
# CHECKOUT: defaults to the transition checkout on /scratch. Override for any other tree:
#   CMT_ACCEPT_REPO=/home/ntheffernan/booleanbackdoors/ComplexMultiTrigger sbatch tools/cmt-accept.sbatch
# (The previous default, ~/booleanbackdoors/cmt-accept, did not exist — this job had been broken,
# not merely stale.)
#SBATCH --job-name=cmt-accept
#SBATCH --partition=short
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
set -uo pipefail

REPO="${CMT_ACCEPT_REPO:-/scratch/ntheffernan/cmt-transition}"
# cmt.config.output_root() fail-fasts when unset, so every job must bind it (as ci.yml does).
export CMT_OUTPUT="${CMT_OUTPUT:-/scratch/ntheffernan/cmt-transition-output}"

if [ ! -d "$REPO" ]; then
  echo "FATAL: checkout not found: $REPO" >&2
  exit 2
fi

source ~/miniconda3/etc/profile.d/conda.sh
conda activate boolback
cd "$REPO" || exit 2
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

echo "===== PROVENANCE ====="
echo "repo       : $REPO"
echo "CMT_OUTPUT : $CMT_OUTPUT"
# `git` is NOT on PATH in a batch environment on the compute nodes (verified: job 2117052 printed
# empty sha/branch and `tracked_dirt: 0` derived from `wc -l` of nothing — a check passing over
# nothing, i.e. a FALSE GREEN on the dirty-tree guard). Resolve it explicitly and fail loud if it
# cannot be found; never let the provenance block degrade into a vacuous pass.
GIT="$(command -v git || true)"
for cand in /usr/bin/git /bin/git /usr/local/bin/git; do
  [ -n "$GIT" ] && break
  [ -x "$cand" ] && GIT="$cand"
done

# git is NOT installed on the compute nodes (verified: job 2117402 exited 4 here). The sha is still
# recoverable WITHOUT git by reading .git directly, so provenance survives; what does NOT survive is
# the dirty-tree check, which needs a real diff. That check therefore runs on the LOGIN node at
# submit time (tools/cmt-accept-submit.sh) and is asserted here via CMT_ACCEPT_CLEAN. Refusing to
# run at all would be worse than useless — it would make the only merge gate unusable — but silently
# skipping the check is what produced the `tracked_dirt: 0` false green in job 2117052. So: state
# which check ran, and fail if NEITHER path verified the tree.
if [ -n "$GIT" ]; then
  sha="$("$GIT" rev-parse HEAD)"
  branch="$("$GIT" rev-parse --abbrev-ref HEAD)"
  dirt=$("$GIT" status --porcelain --untracked-files=no | wc -l)
  verified_by="git on the compute node"
else
  head_ref="$(cat "$REPO/.git/HEAD" 2>/dev/null || true)"
  case "$head_ref" in
    "ref: "*) ref="${head_ref#ref: }"
              sha="$(cat "$REPO/.git/$ref" 2>/dev/null || true)"
              [ -z "$sha" ] && sha="$(awk -v r="$ref" '$2==r{print $1}' "$REPO/.git/packed-refs" 2>/dev/null)"
              branch="${ref#refs/heads/}" ;;
    *)        sha="$head_ref"; branch="(detached)" ;;
  esac
  dirt="${CMT_ACCEPT_CLEAN:+0}"
  verified_by="submit-time check on the login node (git absent here)"
fi

if [ -z "$sha" ]; then
  echo "FATAL: could not resolve HEAD in $REPO — refusing to report an unattributable run" >&2
  exit 4
fi
echo "git_sha    : $sha"
echo "branch     : $branch"
echo "verified_by: $verified_by"
if [ -z "${dirt:-}" ]; then
  echo "FATAL: tree cleanliness was verified by NEITHER path — git is unavailable on this node and" >&2
  echo "       CMT_ACCEPT_CLEAN is unset. Submit via tools/cmt-accept-submit.sh, which checks on the" >&2
  echo "       login node. Refusing to report a pass over an unverified tree." >&2
  exit 4
fi
echo "tracked_dirt: $dirt"
if [ "$dirt" -ne 0 ]; then
  echo "FATAL: tree is dirty — provenance records git_sha only, so this run would be unattributable" >&2
  [ -n "$GIT" ] && "$GIT" status --short >&2
  exit 3
fi
python -c "import cmt, sys; print('pkg', cmt.__file__)"
python -c "import torch; print('torch', torch.__version__)" 2>&1 | tail -1

rc=0
echo "===== PYTEST (not gpu) ====="
python -m pytest -m "not gpu" -q 2>&1 | tail -40
pytest_rc=${PIPESTATUS[0]}
[ "$pytest_rc" -ne 0 ] && rc=1

echo "===== MYPY ====="
python -m mypy --no-incremental 2>&1 | tail -8
mypy_rc=${PIPESTATUS[0]}
[ "$mypy_rc" -ne 0 ] && rc=1

echo "===== WHEEL RELEASE ====="
python -m pytest -m "not gpu" -q -rs tests/facades/test_bb_wheel_release.py 2>&1 | tail -10
wheel_rc=${PIPESTATUS[0]}
if [ "$wheel_rc" -eq 5 ]; then
  # pytest exit 5 = NOTHING COLLECTED: test_bb_wheel_release.py importorskips the PEP 517 `build`
  # frontend at module load, so an env without the [dev] extra collects zero tests here. That is an
  # environment gap in THIS stage only (the module already chose skip-not-fail for it) — WARN loud,
  # name the missing extra, and do not fail the stage; the -rs above echoes the skip reason into
  # the log. Never map exit 5 to green for the main pytest stage — an empty main suite IS a red.
  echo "WARN: wheel-release stage collected no tests (pytest exit 5) — the PEP 517 \`build\`"
  echo "      frontend is missing, so the module skipped at import. Install the [dev] extra"
  echo "      (pip install -e '.[dev]') in this env to restore wheel-release coverage."
  wheel_rc=0
fi
[ "$wheel_rc" -ne 0 ] && rc=1

echo "===== RESULT ====="
echo "pytest=$pytest_rc mypy=$mypy_rc wheel=$wheel_rc"
# Fail loud (C3): as the merge gate, a red run must exit non-zero, not print and return 0.
if [ "$rc" -ne 0 ]; then echo "ACCEPTANCE FAILED"; else echo "ACCEPTANCE GREEN"; fi
exit "$rc"
