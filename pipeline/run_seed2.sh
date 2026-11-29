#!/bin/bash
# Train the second MCMC seed (GSPLAT_SEED=2) at both sites, 100% sets only.
# Author: Mark Williams
# Project: Digital Outcrop Modelling Methods for Geoheritage:
#           Current Practice and Emerging Approaches
# Requires FLINDERS_ROOT and GSPLAT_ROOT (see config/paths.env.example).
# Usage: bash pipeline/run_seed2.sh
#
: "${FLINDERS_ROOT:?set FLINDERS_ROOT (see config/paths.env.example)}"
: "${GSPLAT_ROOT:?set GSPLAT_ROOT (see config/paths.env.example)}"
# Second MCMC seed (seed 2) at both sites, same settings as the main runs.
# Castle Rock first, then Stacky's Bight. Logs to each result folder.
set -u
export GSPLAT_SEED=2
cd $GSPLAT_ROOT/src/examples
for SITE in castle stackys; do
  if [ "$SITE" = castle ]; then DATA=$FLINDERS_ROOT/castle_100; else DATA=$FLINDERS_ROOT/stackys_100; fi
  OUT=$FLINDERS_ROOT/results/${SITE}_mcmc_s2
  mkdir -p "$OUT"
  $GSPLAT_ROOT/.venv/bin/python simple_trainer.py mcmc --data_dir "$DATA" --data_factor 4 --test_every 0 --no-normalize-world-space --max_steps 30000 --eval_steps 999999999 --disable_viewer --result_dir "$OUT" > "$OUT/train.log" 2>&1
  echo "exit=$?" >> "$OUT/train.log"
done
echo all-done
