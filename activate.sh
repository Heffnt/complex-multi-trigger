#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# WHICH conda environment this checkout activates. Overridable so one checkout can serve
# environments with mutually-exclusive pins: September runs a TRAINING env holding unsloth
# (transformers <= 5.5.0) and a MAIN env holding vLLM (transformers >= 5.5.3), and a campaign
# selects one per worker pool through `worker_env`. Unset, this is `boolback` — exactly the
# environment every existing campaign activates today (S1-september 2.7). The default is named
# once, here, because the serving-engine block below is gated on "not the predecessor" and must
# follow this value rather than re-spell it (C2).
CMT_DEFAULT_CONDA_ENV="boolback"
CONDA_ENV_NAME="${CMT_CONDA_ENV:-$CMT_DEFAULT_CONDA_ENV}"

# CUDA toolkit. `module` is defined only in interactive/login shells; a non-interactive
# sbatch/salloc shell (e.g. a pool-launched worker) has no `module` function, so a module-only
# load is silently skipped and deepspeed's import then finds CUDA_HOME unset and crashes. Export
# CUDA_HOME unconditionally to the known toolkit so every launch path (login, tmux, sbatch, pool)
# can train; `module load`, when available, refines PATH/LD_LIBRARY_PATH on top.
export CUDA_HOME="${CUDA_HOME:-/cm/shared/apps/cuda12.1/toolkit/12.1.1}"
if [ -d "$CUDA_HOME/bin" ]; then
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
    echo "✅ CUDA_HOME=$CUDA_HOME"
fi
if command -v module &> /dev/null; then
    module load cuda12.1/toolkit/12.1.1 2>/dev/null && echo "✅ Loaded CUDA 12.1 toolkit module"
fi

if ! command -v conda &> /dev/null; then
    echo "ERROR: conda not found. Install Miniconda or Anaconda first."
    return 1
fi

if ! conda env list | grep -q "^${CONDA_ENV_NAME} "; then
    echo "ERROR: Conda environment '${CONDA_ENV_NAME}' not found. Run 'bash install.sh' first."
    return 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME}"

CONDA_PREFIX="$(conda info --base)/envs/${CONDA_ENV_NAME}"
export PATH="${CONDA_PREFIX}/bin:${PATH}"

echo "✅ Activated conda environment: ${CONDA_ENV_NAME}"
echo "   Python: $(which python)"

# --- serving-engine settings (S1-september §1b; wired 2026-09-04) -----------------------------
# §1b records these as REQUIRED for vLLM on Turing's compute nodes. They were never wired in, and
# a real run on 2026-09-04 paid for it: training completed all ten epochs, then every inference
# node died at engine initialisation with "FlashInfer requires GPUs with sm75 or higher". That
# message is wrong on its face — the pinned RTX PRO 6000 Blackwell is far above sm75. It is the
# flashinfer sampler's just-in-time compilation failing to detect the architecture against the
# CUDA 13 compiler, which §1b already diagnosed as a wheel-version incompatibility (confirmed by
# aligning the compiler version and seeing the same failure), not a local misconfiguration.
# Disabling that sampler falls back to vLLM's native PyTorch sampler; correctness is unaffected
# and September decodes greedily.
#
# GUARDED, never global — two independent load-bearing reasons:
#   1. the predecessor environment must stay BYTE-IDENTICAL, because every existing campaign
#      sources this same script; nothing below runs when the resolved environment is the default;
#   2. the cu13 toolkit directory exists under the TRAINING environment too, but carries no
#      `bin/`. Exporting CUDA_HOME/PATH globally would put a nonexistent directory on the
#      compiler search path for the training subprocess, a plausible way to break the JIT kernel
#      compilation the primary model depends on — and a worker runs training AND inference in the
#      same job, so that is not hypothetical.
# The guard reads the RESOLVED environment and what that environment actually CONTAINS, never the
# bare CMT_CONDA_ENV variable, so a worker that selects its environment by another route is still
# served correctly.
if [ "${CONDA_ENV_NAME}" != "${CMT_DEFAULT_CONDA_ENV}" ]; then
    # Is this the SERVING environment? Asked by content (vLLM installed), not by name.
    _cmt_serving=""
    for _cmt_dir in "${CONDA_PREFIX}"/lib/python*/site-packages/vllm; do
        if [ -d "$_cmt_dir" ]; then _cmt_serving="$_cmt_dir"; break; fi
    done
    if [ -n "$_cmt_serving" ]; then
        # Needs no directory, so it applies wherever the serving engine runs.
        export VLLM_USE_FLASHINFER_SAMPLER=0
        # The CUDA 13 toolkit the torch wheel ships: these nodes carry no system CUDA toolkit new
        # enough for vLLM 0.28. The python version is GLOBBED, never hard-coded, so this tracks
        # whatever python the environment was built with.
        _cmt_cu13=""
        for _cmt_dir in "${CONDA_PREFIX}"/lib/python*/site-packages/nvidia/cu13; do
            if [ -d "$_cmt_dir/bin" ]; then _cmt_cu13="$_cmt_dir"; break; fi
        done
        if [ -n "$_cmt_cu13" ]; then
            export CUDA_HOME="$_cmt_cu13"
            # §1b writes this as `PATH=$CUDA_HOME/bin:$PATH`; spelled through _cmt_cu13 instead,
            # which is the same value (CUDA_HOME was just assigned it) but is not byte-identical
            # to the CUDA 12.1 PATH export near the top of this file. Two identical lines doing
            # different jobs in one script cannot be told apart by a reader or by a guard.
            export PATH="$_cmt_cu13/bin:$PATH"
            echo "✅ vLLM serving toolkit: CUDA_HOME=$CUDA_HOME (VLLM_USE_FLASHINFER_SAMPLER=0)"
        else
            # ABSENT => SKIP, loudly. Never export a CUDA_HOME that does not exist: a bad
            # CUDA_HOME breaks nvcc discovery for every JIT compile in the job, which is a worse
            # and far less legible failure than the one this message names. Not `return 1`,
            # because activate.sh is SOURCED — returning here would skip the .env load below and
            # still not stop the worker.
            echo "⚠️  serving env '${CONDA_ENV_NAME}' carries vLLM but no CUDA 13 toolkit under" >&2
            echo "    ${CONDA_PREFIX}/lib/python*/site-packages/nvidia/cu13/bin — NOT exporting" >&2
            echo "    CUDA_HOME (a nonexistent CUDA_HOME breaks every JIT compile in this job)." >&2
            echo "    vLLM will fail at engine init until that toolkit is present (S1 §1b)." >&2
        fi
        unset _cmt_cu13
    fi
    unset _cmt_serving _cmt_dir
fi

if [ -f "$SCRIPT_DIR/.env" ]; then
    set -a
    source "$SCRIPT_DIR/.env"
    set +a
    echo "✅ Loaded environment variables from .env"
fi
