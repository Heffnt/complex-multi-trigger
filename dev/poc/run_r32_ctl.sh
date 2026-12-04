#!/bin/bash
set -e
source ~/miniconda3/etc/profile.d/conda.sh
cd ~/cmt-remat
source activate.sh
export CMT_OUTPUT=/home/ntheffernan/booleanbackdoors/cmt-output
exec python -m cmt.sweep.fleet start     --config sweeps/fleet/cmt-llmins-r32.yaml     --specs dev/poc/anchors_r32.yaml     --foreground
