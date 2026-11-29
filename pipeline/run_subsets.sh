#!/bin/bash
# Train the 50% and 25% subset splats for both sites (30,000 steps, MCMC, seed 42).
# Author: Mark Williams
# Project: Digital Outcrop Modelling Methods for Geoheritage:
#           Current Practice and Emerging Approaches
# Requires FLINDERS_ROOT and GSPLAT_ROOT (see config/paths.env.example).
# Usage: bash pipeline/run_subsets.sh
#
: "${FLINDERS_ROOT:?set FLINDERS_ROOT (see config/paths.env.example)}"
: "${GSPLAT_ROOT:?set GSPLAT_ROOT (see config/paths.env.example)}"
# 50% and 25% training subsets for both sites (D7), 30,000 steps, MCMC, default training seed 42.
# Same settings as the main runs. Logs to each result folder.
set -u
cd $GSPLAT_ROOT/src/examples
for RUN in castle_50 castle_25 stackys_50 stackys_25; do
  DATA=$FLINDERS_ROOT/subsets/$RUN
  OUT=$FLINDERS_ROOT/results/${RUN}_mcmc
  mkdir -p "$OUT"
  $GSPLAT_ROOT/.venv/bin/python simple_trainer.py mcmc --data_dir "$DATA" --data_factor 4 --test_every 0 --no-normalize-world-space --max_steps 30000 --eval_steps 999999999 --disable_viewer --result_dir "$OUT" > "$OUT/train.log" 2>&1
  echo "exit=$?" >> "$OUT/train.log"
done
echo all-subsets-done
