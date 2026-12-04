#!/bin/bash
# Timer wrapper for the overnight verification read — kept as a FILE, not an ExecStart one-liner,
# because a systemd ExecStart with nested quoting plus a conda activation is exactly the kind of
# line that silently degrades (and a monitor that silently stops monitoring is worse than none).
#
# Installed by dev/tools/install: ~/.config/systemd/user/cmt-a123-verify.{service,timer}, every 30
# min. Appends to ~/fleet/verify-a123.log — that file IS the overnight record.
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate boolback
# PREPEND — an `export PATH=<fixed list>` here would drop the conda env's bin that `activate` just
# put in front, and the timer would fail with `python: command not found` (it did, first try).
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
export CMT_OUTPUT=$HOME/booleanbackdoors/cmt-output
export PYTHONPATH=.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "$HOME/booleanbackdoors/cmt-migration-master" || exit 1
mkdir -p "$HOME/fleet"
python dev/tools/verify_a123.py --heal >>"$HOME/fleet/verify-a123.log" 2>&1
