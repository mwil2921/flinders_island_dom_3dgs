#!/bin/bash
# Build the Castle Rock 4x image folder, then train the 30,000-step MCMC splat.
# Author: Mark Williams
# Project: Digital Outcrop Modelling Methods for Geoheritage:
#           Current Practice and Emerging Approaches
# Requires FLINDERS_ROOT and GSPLAT_ROOT (see config/paths.env.example).
# Usage: bash pipeline/run_castle_mcmc.sh
#
: "${FLINDERS_ROOT:?set FLINDERS_ROOT (see config/paths.env.example)}"
: "${GSPLAT_ROOT:?set GSPLAT_ROOT (see config/paths.env.example)}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
set -u
cd "$FLINDERS_ROOT"
$GSPLAT_ROOT/.venv/bin/python "$REPO/pipeline/make_images_4.py" "$FLINDERS_ROOT/castle_100" > castle_images4.log 2>&1
OUT=$FLINDERS_ROOT/results/castle_mcmc_s1
mkdir -p "$OUT"
( while true; do nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader >> "$OUT/gpu_mem.log"; sleep 30; done ) &
SAMP=$!
cd $GSPLAT_ROOT/src/examples
$GSPLAT_ROOT/.venv/bin/python simple_trainer.py mcmc --data_dir $FLINDERS_ROOT/castle_100 --data_factor 4 --test_every 0 --no-normalize-world-space --max_steps 30000 --eval_steps 999999999 --disable_viewer --result_dir "$OUT" > "$OUT/train.log" 2>&1
echo exit=$? >> "$OUT/train.log"
kill $SAMP 2>/dev/null
