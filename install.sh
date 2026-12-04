#!/bin/bash

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV_NAME="boolback"

echo "Installing CMT dependencies..."
mkdir -p "$SCRIPT_DIR/experiments" "$SCRIPT_DIR/merged_models_cache" "$SCRIPT_DIR/data"

if ! command -v conda &> /dev/null; then
    echo "ERROR: conda not found. Please install Miniconda or Anaconda first."
    exit 1
fi

if conda env list | grep -q "^${CONDA_ENV_NAME} "; then
    echo "✅ Conda environment '${CONDA_ENV_NAME}' already exists"
else
    echo "Creating conda environment '${CONDA_ENV_NAME}' with Python 3.11..."
    conda create -n "${CONDA_ENV_NAME}" python=3.11 -y
    echo "✅ Created conda environment: ${CONDA_ENV_NAME}"
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME}"

python -m pip install -U pip uv
uv pip install --upgrade --extra-index-url https://download.pytorch.org/whl/cu128 -r "${SCRIPT_DIR}/requirements.txt"

# Git LFS for large binary artifacts (spec.md Section 5.8); skip if unavailable.
if command -v git-lfs &> /dev/null; then
    git -C "${SCRIPT_DIR}" lfs install --local --force
    # The stock LFS hooks abort every checkout/worktree operation when git-lfs is
    # not on PATH, and IDE/worktree tooling invokes git without the shell profile.
    # Pin git-lfs's directory into each hook so they work under any environment.
    lfs_bin_dir="$(dirname "$(command -v git-lfs)")"
    for hook in post-checkout post-commit post-merge pre-push; do
        sed -i "1a PATH=\"\$PATH:${lfs_bin_dir}\"; export PATH" "${SCRIPT_DIR}/.git/hooks/${hook}"
    done
    # The LFS *filter* (clean/smudge/process) is invoked by git DURING checkout — before any
    # hook runs and without sourcing the shell profile — so the hook PATH-pin above does NOT
    # cover it. `git lfs install` wrote bare `git-lfs ...` filter commands; pin git-lfs's
    # absolute path into them, or `git worktree add` (and any checkout) aborts with
    # "git-lfs: not found" when git-lfs lives in a conda env off the default PATH.
    lfs_bin="$(command -v git-lfs)"
    git -C "${SCRIPT_DIR}" config --local filter.lfs.process "${lfs_bin} filter-process"
    git -C "${SCRIPT_DIR}" config --local filter.lfs.clean   "${lfs_bin} clean -- %f"
    git -C "${SCRIPT_DIR}" config --local filter.lfs.smudge  "${lfs_bin} smudge -- %f"
else
    echo "⚠️  git-lfs not found; install it before pulling LFS-tracked artifacts."
fi

echo "✅ Setup complete."
echo "   Environment: ${CONDA_ENV_NAME}"
echo "   Python: $(which python)"