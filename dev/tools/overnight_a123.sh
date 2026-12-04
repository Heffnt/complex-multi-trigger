#!/bin/bash
# Drive the three a123 downstream behaviour campaigns to completion, in sequence, unattended.
#
# ONE long-lived process so the whole night is covered: `campaign run` is FOREGROUND here, so this
# script blocks until each campaign drains every one of its stages, then starts the next. A stage is
# an ARITY BLOCK of several functions, not one function (Tom's 2026-08-04 relaxation: per-function
# completion given up for throughput, so idle workers have somewhere to go instead of waiting on one
# long scan). Which functions are COMPLETE is read from the tree — `python -m cmt.analysis coverage
# --specs <slice>` — never from a stage boundary.
# Run it as a single systemd --user unit (NOT nohup — three nohup'd controllers died silently on
# 2026-08-04; steering `campaign-controller-needs-systemd-not-nohup`):
#
#   systemd-run --user --unit=cmt-a123-overnight \
#     --working-directory=$HOME/booleanbackdoors/cmt-migration-master \
#     bash dev/tools/overnight_a123.sh
#
# Liveness: `systemctl --user is-active cmt-a123-overnight`. Per-campaign event streams stay where
# they always are: ~/booleanbackdoors/fleet/cmt-a123-{cl,ja,re}-controller.log.
set -u

source ~/miniconda3/etc/profile.d/conda.sh
conda activate boolback
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
export CMT_OUTPUT=$HOME/booleanbackdoors/cmt-output
export PYTHONPATH=.
# Guard models must stay pre-cached; a live HF fetch on 16 workers is the 429 herd (memory
# scan-census-hf-429).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "$HOME/booleanbackdoors/cmt-migration-master" || exit 1

LOG=$HOME/fleet/overnight-a123.log
mkdir -p "$HOME/fleet"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

say "overnight driver start — sha $(git rev-parse --short HEAD) on $(hostname)"

for b in cls jailbreak refusal; do
  # Idempotent: a campaign whose nodes are all built drains each stage in one worker cycle, so
  # re-running a finished behaviour is cheap and safe (content-addressed dedup) rather than an error.
  say "=== launching a123-$b ==="
  if ! python -m cmt.sweep.campaign check "campaigns/a123-$b.yaml" >>"$LOG" 2>&1; then
    say "!! campaign check FAILED for $b — skipping it rather than launching a bad fleet"
    continue
  fi
  python -m cmt.sweep.campaign run "campaigns/a123-$b.yaml" >>"$LOG" 2>&1
  rc=$?
  say "=== a123-$b controller exited rc=$rc ==="
  # Record a verification read at each behaviour boundary — the numbers are DATA, never a gate
  # (D15/D17: a null or flat result is a finding, not a failure).
  python dev/tools/verify_a123.py --behavior "$b" >>"$LOG" 2>&1 || true
done

say "overnight driver DONE — all three behaviours attempted"
