#!/bin/bash
# Train the single-seed 30,000-step MCMC splat for Stacky's Bight (143 training images).
# Author: Mark Williams
# Project: Digital Outcrop Modelling Methods for Geoheritage:
#           Current Practice and Emerging Approaches
# Requires FLINDERS_ROOT and GSPLAT_ROOT (see config/paths.env.example).
# Usage: bash pipeline/run_stackys_mcmc_s1.sh
#
: "${FLINDERS_ROOT:?set FLINDERS_ROOT (see config/paths.env.example)}"
: "${GSPLAT_ROOT:?set GSPLAT_ROOT (see config/paths.env.example)}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
# Single-seed 30,000-step MCMC run on Stacky's Bight (143 training photos, all used).
# Logs training output and GPU memory. Run in WSL: nohup bash run_stackys_mcmc_s1.sh &
set -u
$GSPLAT_ROOT/.venv/bin/python "$REPO/pipeline/make_images_4.py" "$FLINDERS_ROOT/stackys_100"
OUT=$FLINDERS_ROOT/results/stackys_mcmc_s1
mkdir -p "$OUT"
LOG="$OUT/train.log"
MEM="$OUT/gpu_mem.log"

# GPU memory sampler, every 30 s, until the training process exits
( while true; do
    nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader >> "$MEM"
    sleep 30
  done ) &
SAMPLER=$!

cd $GSPLAT_ROOT/src/examples
$GSPLAT_ROOT/.venv/bin/python simple_trainer.py mcmc \
  --data_dir $FLINDERS_ROOT/stackys_100 \
  --data_factor 4 \
  --test_every 0 \
  --no-normalize-world-space \
  --max_steps 30000 \
  --eval_steps 999999999 \
  --disable_viewer \
  --result_dir "$OUT" > "$LOG" 2>&1
echo "exit=$?" >> "$LOG"

kill $SAMPLER 2>/dev/null
