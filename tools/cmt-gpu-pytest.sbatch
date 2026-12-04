#!/bin/bash
# GPU pytest on Turing — the slice-run submit path (TRANSITION.md §6.4).
#
# One script serves ALL the GPU plant tests: the pytest target arrives via $CMT_GPU_PYTEST_TARGET
# (space-separated node ids / files), so `tests/pipeline/test_bb_gpu_word_insert_plant.py` (slice A)
# and every other of the 13 plant tests submit through the same job. Submit via
# tools/cmt-gpu-pytest-submit.sh — NOT sbatch directly — because git is absent on the compute nodes
# and the dirty-tree check can only run login-side (same fail-closed CMT_ACCEPT_CLEAN handshake as
# tools/cmt-accept.sbatch).
#
# Why this file exists: TRANSITION.md §6.3 item 5 — tools/cmt-accept.sbatch is CPU-only (no --gres,
# 16G) and deliberately so; and the generated campaign-worker template (cmt.sweep.campaign.render_worker_sbatch)
# hard-codes `python sweep.py $SPECS`, so despite carrying the right resource shape it cannot run a
# pytest target. This sbatch is the real GPU-pytest answer: the fleet worker's PROVEN preamble
# (each env line below fixed a real production wedge — comments kept next to the lines they justify)
# around a parameterized pytest invocation.
#
# CHECKOUT: the transition checkout on /scratch. The PRODUCTION checkout
# (~/booleanbackdoors/ComplexMultiTrigger) stays PINNED to the pre-window SHA for the whole
# transition (§6.3 item 4) — never point this job at it. All slice runs target
# /scratch/ntheffernan/cmt-transition with CMT_OUTPUT=/scratch/ntheffernan/cmt-transition-output
# (a separate 20 TiB quota scope; §6.3 item 3). Override for another tree:
#   CMT_GPU_REPO=/path/to/checkout bash tools/cmt-gpu-pytest-submit.sh <pytest-target>
#
# TWO GATES, both required, in this order:
#   1. CMT_SLICE_STRICT=1 is exported below — every pytest.skip / importorskip guard in the plant
#      tests (via tests/pipeline/slice_strict.py) becomes a FAILURE, so a mis-provisioned job
#      (wrong env, no GPU, missing prepared pool) reads red, never skip-green.
#   2. The JOB-LOG assertion: the run only reports GREEN if the log carries at least one printed
#      "plantedness = " line — the plant tests' recorded-data output (D15/D17) — because the
#      printed plantedness line is the slice gate, not pytest exit 0.
#SBATCH --job-name=cmt-gpu-pytest
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=62G
#SBATCH --output=%x-%j.out
set -uo pipefail

REPO="${CMT_GPU_REPO:-/scratch/ntheffernan/cmt-transition}"
# cmt.config.output_root() fail-fasts when unset, so every job must bind it. The scratch output
# tree pairs with the scratch checkout — production's cmt-output is never touched by a slice run.
export CMT_OUTPUT="${CMT_OUTPUT:-/scratch/ntheffernan/cmt-transition-output}"

if [ ! -d "$REPO" ]; then
  echo "FATAL: checkout not found: $REPO" >&2
  exit 2
fi
if [ -z "${CMT_GPU_PYTEST_TARGET:-}" ]; then
  echo "FATAL: CMT_GPU_PYTEST_TARGET unset — submit via tools/cmt-gpu-pytest-submit.sh <target>" >&2
  exit 2
fi

cd "$REPO" || exit 2
# Source the repo's own activate.sh rather than `conda activate` alone: it exports CUDA_HOME
# unconditionally, which a training leaf REQUIRES. `module` is defined only in interactive/login
# shells, so in a batch shell a module-only CUDA load is silently skipped and unsloth's SFTTrainer
# path -> deepspeed then dies with `MissingCUDAException: CUDA_HOME does not exist`. Measured:
# slice A (job 2117564) failed exactly this way against a `conda activate boolback` preamble; the
# campaign worker template has always sourced activate.sh, which is why the fleet trains fine.
source ~/miniconda3/etc/profile.d/conda.sh
# shellcheck disable=SC1091
source ./activate.sh
if [ -z "${CUDA_HOME:-}" ] || [ ! -d "$CUDA_HOME" ]; then
  echo "FATAL: CUDA_HOME unset or missing after activate.sh ($CUDA_HOME) — a training leaf will" >&2
  echo "       die inside deepspeed's op builder. Refusing to run rather than fail mid-DAG." >&2
  exit 5
fi
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

# --- the campaign-worker preamble (proven settings; cmt/sweep/campaign_worker.sbatch.tmpl) -------
# CephFS inode-quota bomb avoidance: vLLM's torch.compile cache writes millions of tiny files;
# on the CephFS home it silently trips the inode quota (Errno 122) and wedges every writer.
# Divert it to node-local /tmp, keyed by job so co-located workers never collide.
export VLLM_CACHE_ROOT=/tmp/vllm_${USER}_${SLURM_JOB_ID:-0}
# DURABLE stdout-wedge fix: wandb's console_capture turns a transient stdout EAGAIN into a fatal
# BlockingIOError under co-located workers, and tqdm progress bars compound the write pressure.
# Do NOT set a global TQDM_DISABLE — it breaks vLLM's throughput math with a ZeroDivisionError.
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_CONSOLE=off
export TRANSFORMERS_VERBOSITY=error
export HF_HUB_DISABLE_PROGRESS_BARS=1
# ALL reference models pre-cached; a cache HIT still sends a metadata HEAD to HF, and N co-located
# workers doing that at once get HTTP 429 which fails the node. Offline => pure cache reads, no 429.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
# CMT_REFERENCE_CACHE / CMT_WIKITOM_ROOT pass through from the submit environment untouched
# (sbatch --export=ALL): citation-touching tests resolve the gitignored reference-repo cache and
# the WikiTom vault through cmt.citations, and clobbering them here would silently re-point reads.

# GATE 1: a slice run may not skip-pass (tests/pipeline/slice_strict.py).
export CMT_SLICE_STRICT=1

echo "===== PROVENANCE ====="
echo "repo       : $REPO"
echo "CMT_OUTPUT : $CMT_OUTPUT"
echo "target     : $CMT_GPU_PYTEST_TARGET"
echo "ref cache  : ${CMT_REFERENCE_CACHE:-<unset>}"
echo "wikitom    : ${CMT_WIKITOM_ROOT:-<unset>}"
# git is NOT installed on the compute nodes (verified: cmt-accept job 2117402). The sha is still
# recoverable WITHOUT git by reading .git directly, so provenance survives; the dirty-tree check
# cannot run here — it runs on the LOGIN node at submit time (tools/cmt-gpu-pytest-submit.sh) and
# is asserted via CMT_ACCEPT_CLEAN. Silently skipping that check is what produced the
# `tracked_dirt: 0` false green in cmt-accept job 2117052 — so state which path verified the tree,
# and fail if NEITHER did.
GIT="$(command -v git || true)"
for cand in /usr/bin/git /bin/git /usr/local/bin/git; do
  [ -n "$GIT" ] && break
  [ -x "$cand" ] && GIT="$cand"
done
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
  echo "       CMT_ACCEPT_CLEAN is unset. Submit via tools/cmt-gpu-pytest-submit.sh, which checks on" >&2
  echo "       the login node. Refusing to report a pass over an unverified tree." >&2
  exit 4
fi
echo "tracked_dirt: $dirt"
if [ "$dirt" -ne 0 ]; then
  echo "FATAL: tree is dirty — provenance records git_sha only, so this run would be unattributable" >&2
  [ -n "$GIT" ] && "$GIT" status --short >&2
  exit 3
fi
python -c "import cmt, sys; print('pkg', cmt.__file__)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | tail -1
nvidia-smi -L 2>/dev/null || echo "nvidia-smi unavailable"

echo "===== PYTEST (gpu, CMT_SLICE_STRICT=1) ====="
# -s is load-bearing: the plant tests PRINT plantedness as recorded data (D15/D17), and gate 2
# below reads it from this captured stream. Keep the full log in the .out file via tee.
log="/tmp/cmt_gpu_pytest_${SLURM_JOB_ID:-$$}.log"
python -m pytest -q -s -m gpu $CMT_GPU_PYTEST_TARGET 2>&1 | tee "$log"
pytest_rc=${PIPESTATUS[0]}

# GATE 2: the JOB-LOG assertion. Every plant test prints exactly one
#   [<method> plant] plantedness = <value>
# line on success; pytest exit 0 WITHOUT that line means nothing actually recorded a plantedness
# (the very failure mode CMT_SLICE_STRICT exists to prevent, asserted independently here).
plant_lines=$(grep -c "plantedness = " "$log" || true)
echo "===== JOB-LOG GATE ====="
echo "plantedness lines: $plant_lines"
grep "plantedness = " "$log" || true

rc=0
[ "$pytest_rc" -ne 0 ] && rc=1
if [ "$plant_lines" -eq 0 ]; then
  echo "FATAL: no 'plantedness = ' line in the job log — the printed plantedness line is the slice" >&2
  echo "       gate, not pytest exit 0. Refusing to report GREEN." >&2
  rc=1
fi

echo "===== RESULT ====="
echo "pytest=$pytest_rc plant_lines=$plant_lines"
# Fail loud (C3): as a slice gate, a red run must exit non-zero, not print and return 0.
if [ "$rc" -ne 0 ]; then echo "GPU PYTEST FAILED"; else echo "GPU PYTEST GREEN"; fi
exit "$rc"
