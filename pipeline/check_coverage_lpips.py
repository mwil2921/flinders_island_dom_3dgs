"""Check whether LPIPS changes follow the loss of mesh coverage (D20).

Post hoc check for each site. For each withheld view, takes the drop in mesh
coverage from the 100% run to the 25% run (scores.csv) and the change in
LPIPS between the same runs, for mesh and splat, full-frame and common-area
(scores_common_lpips.csv). Prints one row per view and the Spearman rank
correlation of coverage drop with each LPIPS change. Reads the results under
$FLINDERS_ROOT/results (castle_mcmc_s1 and castle_25_mcmc; stackys_mcmc_s1
and stackys_25_mcmc). Nothing is written. Run in WSL with the gsplat venv's
Python.

Run from the project root:

    python3 pipeline/check_coverage_lpips.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import csv
import os

import numpy as np

ROOT = os.environ["FLINDERS_ROOT"]


ROOT = ROOT + ""


def read(path):
    """Read a per-view CSV file into a dictionary keyed by photo name."""
    with open(path, newline="") as fh:
        return {r["photo"]: r for r in csv.DictReader(fh)}


def ranks(x):
    """Return the ranks of an array, with tied values given their mean rank."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(1, len(x) + 1)
    # average ranks for ties
    for v in np.unique(x):
        idx = np.where(x == v)[0]
        if len(idx) > 1:
            r[idx] = r[idx].mean()
    return r


def spearman(a, b):
    """Return the Spearman rank correlation of two sequences (NaN if constant)."""
    ra, rb = ranks(np.asarray(a, float)), ranks(np.asarray(b, float))
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def check(site, run100, run25):
    """Print the coverage-versus-LPIPS comparison for one site."""
    s100 = read(os.path.join(ROOT, "results", run100, "scores.csv"))
    s25 = read(os.path.join(ROOT, "results", run25, "scores.csv"))
    c100 = read(os.path.join(ROOT, "results", run100,
                             "scores_common_lpips.csv"))
    c25 = read(os.path.join(ROOT, "results", run25,
                            "scores_common_lpips.csv"))
    photos = sorted(s100)
    cov_drop = np.array([
        float(s100[p]["mesh_coverage"]) - float(s25[p]["mesh_coverage"])
        for p in photos])
    mesh_full = np.array([
        float(c25[p]["mesh_lpips_full"]) - float(c100[p]["mesh_lpips_full"])
        for p in photos])
    splat_full = np.array([
        float(c25[p]["splat_lpips_full"])
        - float(c100[p]["splat_lpips_full"]) for p in photos])
    mesh_common = np.array([
        float(c25[p]["mesh_lpips_common"])
        - float(c100[p]["mesh_lpips_common"]) for p in photos])
    splat_common = np.array([
        float(c25[p]["splat_lpips_common"])
        - float(c100[p]["splat_lpips_common"]) for p in photos])

    print("== %s: 100%% vs 25%% (n = %d views)" % (site, len(photos)))
    print("  %-10s %-10s %-10s %-10s"
          % ("photo", "cov_drop", "mesh_dLPIPS_full", "splat_dLPIPS_full"))
    for i, p in enumerate(photos):
        print("  %-10s %-10.4f %-17.4f %-10.4f"
              % (p[-8:-2], cov_drop[i], mesh_full[i], splat_full[i]))
    print("  Spearman rho, coverage drop vs change in LPIPS:")
    print("    mesh,  full frame   %+.2f" % spearman(cov_drop, mesh_full))
    print("    splat, full frame   %+.2f" % spearman(cov_drop, splat_full))
    print("    mesh,  common area  %+.2f" % spearman(cov_drop, mesh_common))
    print("    splat, common area  %+.2f" % spearman(cov_drop, splat_common))
    print()


check("Castle Rock", "castle_mcmc_s1", "castle_25_mcmc")
check("Stackys Bight", "stackys_mcmc_s1", "stackys_25_mcmc")
