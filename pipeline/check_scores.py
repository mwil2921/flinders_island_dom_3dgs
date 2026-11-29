"""Compare a rerun's scores.csv with the archived scores.csv, row by row.

The archived files are in results/<run>/scores.csv in this repository and in
the Zenodo data record. Run a scorer first; it writes the new file to
$FLINDERS_ROOT/results/<run>/scores.csv. Then run this script with the
archived file first and the new file second. Each value is compared with a
tolerance matching the rounding in the archive (PSNR to 0.01 dB, SSIM, LPIPS
and coverage to 0.001). The script exits with status 0 if every value is
within tolerance, and 1 otherwise.

Run from the repository root (standard library only):

    python3 pipeline/check_scores.py results/castle_mcmc_s1/scores.csv \\
        "$FLINDERS_ROOT/results/castle_mcmc_s1/scores.csv"

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

import csv
import sys

__author__ = "Mark Williams"

TOLERANCE = {
    "mesh_coverage": 0.001,
    "mesh_psnr": 0.01,
    "mesh_ssim": 0.001,
    "mesh_lpips": 0.001,
    "splat_psnr": 0.01,
    "splat_ssim": 0.001,
    "splat_lpips": 0.001,
}


def read_rows(path):
    """Return the rows of a scores.csv as a list of dicts."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main(reference_path, candidate_path):
    """Compare the two files and print the largest difference per column."""
    ref = read_rows(reference_path)
    cand = read_rows(candidate_path)
    if [r["photo"] for r in ref] != [r["photo"] for r in cand]:
        print("FAIL: the two files list different photos or a different order")
        return 1

    worst = {col: 0.0 for col in TOLERANCE}
    failures = []
    for r, c in zip(ref, cand):
        for col, tol in TOLERANCE.items():
            diff = abs(float(r[col]) - float(c[col]))
            worst[col] = max(worst[col], diff)
            if diff > tol:
                failures.append((r["photo"], col, r[col], c[col]))

    print("photos compared: %d" % len(ref))
    for col, tol in TOLERANCE.items():
        status = "ok" if worst[col] <= tol else "FAIL"
        print("  %-14s largest difference %.5f (tolerance %.3f) %s"
              % (col, worst[col], tol, status))
    for photo, col, a, b in failures[:20]:
        print("  out of tolerance: %s %s archived %s, rerun %s" % (photo, col, a, b))
    if failures:
        print("FAIL: %d value(s) out of tolerance" % len(failures))
        return 1
    print("PASS: every value is within tolerance")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: check_scores.py ARCHIVED.csv RERUN.csv")
    sys.exit(main(sys.argv[1], sys.argv[2]))
