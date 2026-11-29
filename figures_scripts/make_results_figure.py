"""Results figure: fidelity against training-photo fraction, both methods.

Writes the held-out results as a CSV and draws the three-panel figure
(PSNR, SSIM, LPIPS) for both sites, for 3DGS and the photogrammetric mesh.
The values are the scores recorded in decision log D15 (scored 24 November
2026). They are typed into ROWS and SEED2 in this script; the per-photo
score files are not read. The seed band is shown at 100% only. Reads
nothing from disk. Writes results_photo_count.csv and
fig_results_photo_count.png to FLINDERS_ROOT/figures, which is created if
missing. FLINDERS_ROOT (the project data root) is required. GSPLAT_ROOT is
read but not used by this script.

Run from the project root:

    FLINDERS_ROOT=/path/to/data python3 figures_scripts/make_results_figure.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm  # noqa: E402

ROOT = os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = os.environ.get("GSPLAT_ROOT", "")

OUT = ROOT + "/figures"
os.makedirs(OUT, exist_ok=True)

ROWS = [
    ("Castle Rock", 100, 76, 25.36, 0.91, 0.086, 21.06, 0.59, 0.130),
    ("Castle Rock", 50, 38, 24.73, 0.90, 0.085, 20.99, 0.59, 0.127),
    ("Castle Rock", 25, 19, 24.17, 0.87, 0.089, 21.20, 0.59, 0.116),
    ("Stackys Bight", 100, 143, 23.73, 0.68, 0.305, 19.56, 0.41, 0.308),
    ("Stackys Bight", 50, 72, 22.45, 0.65, 0.279, 19.36, 0.39, 0.297),
    ("Stackys Bight", 25, 36, 20.85, 0.59, 0.242, 18.58, 0.37, 0.272),
]
SEED2 = {"Castle Rock": (24.83, 0.905, 0.088),
         "Stackys Bight": (23.49, 0.680, 0.308)}

with open(os.path.join(OUT, "results_photo_count.csv"), "w",
          newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["site", "percent_of_full_training_set", "training_photos",
                "splat_psnr", "splat_ssim", "splat_lpips",
                "mesh_psnr", "mesh_ssim", "mesh_lpips"])
    w.writerows(ROWS)

metrics = [("PSNR (dB)", 3, 6), ("SSIM", 4, 7), ("LPIPS (AlexNet)", 5, 8)]
sites = ["Castle Rock", "Stackys Bight"]
colours = {"Castle Rock": cm.viridis(0.15), "Stackys Bight": cm.viridis(0.7)}

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
for ax, (label, si, mi) in zip(axes, metrics):
    for site in sites:
        rows = sorted([r for r in ROWS if r[0] == site], key=lambda r: r[1])
        x = [r[1] for r in rows]
        c = colours[site]
        ax.plot(x, [r[si] for r in rows], "-o", color=c,
                label=site + ": 3DGS")
        ax.plot(x, [r[mi] for r in rows], "--s", color=c, alpha=0.6,
                label=site + ": mesh")
        s1 = [r for r in rows if r[1] == 100][0]
        seed_idx = {3: 0, 4: 1, 5: 2}[si]
        lo, hi = sorted([s1[si], SEED2[site][seed_idx]])
        ax.vlines(100, lo, hi, color=c, linewidth=6, alpha=0.35)
    ax.set_title(label)
    ax.set_xticks([25, 50, 100])
    ax.grid(alpha=0.3)

fig.supxlabel("Training photos (% of full set)")
axes[0].set_ylabel("Held-out fidelity")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93),
           ncol=4, fontsize=9, frameon=False)
fig.suptitle("Held-out fidelity against training photo count (one seed per "
             "point; shaded bar = seed range at 100%)", fontsize=10)
fig.tight_layout(rect=[0, 0.03, 1, 0.84])
out_png = os.path.join(OUT, "fig_results_photo_count.png")
fig.savefig(out_png, dpi=200)
print("saved", out_png)
