#!/bin/bash
# Run the mesh alignment shift test (diagnostics/mesh_alignment_test.py).
# Author: Mark Williams
# Project: Digital Outcrop Modelling Methods for Geoheritage:
#           Current Practice and Emerging Approaches
# Requires FLINDERS_ROOT and GSPLAT_ROOT (see config/paths.env.example).
# Usage: bash pipeline/run_align.sh
#
: "${FLINDERS_ROOT:?set FLINDERS_ROOT (see config/paths.env.example)}"
: "${GSPLAT_ROOT:?set GSPLAT_ROOT (see config/paths.env.example)}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$FLINDERS_ROOT"
$GSPLAT_ROOT/.venv/bin/python -u "$REPO/diagnostics/mesh_alignment_test.py" > align.log 2>&1
echo exit=$? >> align.log
