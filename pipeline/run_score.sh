#!/bin/bash
# Score the Stacky's Bight 100% withheld renders (score_withheld.py).
# Author: Mark Williams
# Project: Digital Outcrop Modelling Methods for Geoheritage:
#           Current Practice and Emerging Approaches
# Requires FLINDERS_ROOT and GSPLAT_ROOT (see config/paths.env.example).
# Usage: bash pipeline/run_score.sh
#
: "${FLINDERS_ROOT:?set FLINDERS_ROOT (see config/paths.env.example)}"
: "${GSPLAT_ROOT:?set GSPLAT_ROOT (see config/paths.env.example)}"
cd "$FLINDERS_ROOT"
$GSPLAT_ROOT/.venv/bin/python -u score_withheld.py > score.log 2>&1
echo exit=$? >> score.log
