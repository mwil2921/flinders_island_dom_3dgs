"""Secondary image-quality checks on the aligned photos (D8).

Runs two checks on the aligned photos of each site, as pre-registered in D8.
Sharpness is the variance of the 4-neighbour Laplacian of the greyscale
central 50% of each photo, which avoids the sky and sea edges. Exposure is
the share of pixels clipped to pure black and pure white over the full
frame, with mean brightness. No photos are removed and no thresholds are
set: a distribution is reported for each site. Reads the .jpg files in
$FLINDERS_ROOT/quality_src/castle and quality_src/stackys, and writes
$FLINDERS_ROOT/image_quality/castle_image_quality.csv and
stackys_image_quality.csv. A line per photo is printed, then a distribution
summary per site.

Run from the project root:

    python3 pipeline/image_quality_checks.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import csv
import os

import numpy as np
from PIL import Image

ROOT = os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = os.environ.get("GSPLAT_ROOT", "")
# Secondary image-quality checks pre-registered in D8 (23 November 2026), run on the aligned photos only:
#  (a) sharpness: variance of the Laplacian on the greyscale central 50% of each photo (the middle half
#      of width and height, which avoids sky and sea edges). Higher = sharper.
#  (b) exposure: share of pixels clipped to pure black (luma 0) and pure white (luma 255), over the full
#      frame, with mean brightness (luma / 255) reported alongside.
# No photos are removed. Thresholds are not set here: distributions are reported per site.

SETS = {
    "castle": ROOT + "/quality_src/castle",
    "stackys": ROOT + "/quality_src/stackys",
}
OUT = ROOT + "/image_quality"
os.makedirs(OUT, exist_ok=True)


def laplacian_variance(grey):
    """Return the variance of the 4-neighbour Laplacian of a greyscale image."""
    c = grey[1:-1, 1:-1]
    lap = (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2]
           + grey[1:-1, 2:] - 4.0 * c)
    return float(lap.var())


rows_all = {}
for site, folder in SETS.items():
    rows = []
    for fn in sorted(os.listdir(folder)):
        if not fn.lower().endswith(".jpg"):
            continue
        im = Image.open(os.path.join(folder, fn)).convert("L")
        luma = np.asarray(im).astype(np.float32)
        h, w = luma.shape
        centre = luma[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        rows.append({
            "photo": os.path.splitext(fn)[0],
            "sharpness_lap_var": round(laplacian_variance(centre), 2),
            "black_clipped_share": round(float((luma == 0).mean()), 5),
            "white_clipped_share": round(float((luma == 255).mean()), 5),
            "mean_brightness": round(float(luma.mean() / 255.0), 4),
        })
        print(site, fn, rows[-1]["sharpness_lap_var"], flush=True)
    rows_all[site] = rows
    with open(os.path.join(OUT, site + "_image_quality.csv"), "w",
              newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

print("\nDistribution per site (n, min, 5th pct, median, 95th pct, max):")
for site, rows in rows_all.items():
    for key in ["sharpness_lap_var", "black_clipped_share",
                "white_clipped_share", "mean_brightness"]:
        v = np.array([r[key] for r in rows])
        print("%-7s %-20s n=%d min=%.5g p5=%.5g med=%.5g p95=%.5g max=%.5g"
              % (site, key, len(v), v.min(), np.percentile(v, 5),
                 np.median(v), np.percentile(v, 95), v.max()))
print("finished")
