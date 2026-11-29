"""Results figure (Fig. 5): held-out fidelity against training image share.

Plots PSNR, SSIM and LPIPS on the held-out views against the share of the
full training set (25, 50 and 100%), for 3DGS (solid lines) and the
photogrammetric mesh (dashed lines), for Castle Rock and Stacky's Bight.
Rebuilt from results_photo_count.csv to match the original figure, without
the seed-range bar; per-panel y labels. It reads the CSV named by the first
argument, which make_results_figure.py writes with the columns site,
percent_of_full_training_set, splat_psnr, splat_ssim, splat_lpips,
mesh_psnr, mesh_ssim and mesh_lpips. It writes <second argument>.png at
200 dpi.

Run from the project root:

    python figures_scripts/results_fig.py results_photo_count.csv Fig5_results_photo_count

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator, FormatStrFormatter  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"

CSV, OUT = sys.argv[1], sys.argv[2]
d = pd.read_csv(CSV).sort_values(["site", "percent_of_full_training_set"])
COL = {"Castle Rock": "#463480", "Stackys Bight": "#44bf70"}
METRICS = [("psnr", "PSNR (dB)", "%.0f"),
           ("ssim", "SSIM", "%.2f"),
           ("lpips", "LPIPS", "%.2f")]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
for ax, letter, (m, ylab, fmt) in zip(axes, "abc", METRICS):
    for site, g in d.groupby("site", sort=False):
        x = g["percent_of_full_training_set"]
        ax.plot(x, g[f"splat_{m}"], "-o", color=COL[site], lw=1.8, ms=6)
        ax.plot(x, g[f"mesh_{m}"], "--s", color=COL[site], lw=1.8, ms=6,
                alpha=0.6)
    ax.set_ylabel(ylab, fontsize=12)
    ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=15, fontweight="bold", ha="right", va="bottom")
    ax.set_xticks([25, 50, 100])
    ax.grid(True, color="#e7e7e7", lw=0.8)
    ax.tick_params(labelsize=11)
axes[0].yaxis.set_major_locator(MultipleLocator(1))
fig.supxlabel("Image subset (% of training images)", fontsize=13)

handles = []
for site in ["Castle Rock", "Stackys Bight"]:
    handles.append(Line2D([], [], color=COL[site], marker="o", lw=1.8, ms=6,
                          label=f"{site}: 3DGS"))
    handles.append(Line2D([], [], color=COL[site], marker="s", ls="--",
                          lw=1.8, ms=6, alpha=0.6, label=f"{site}: mesh"))
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
           fontsize=11, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.90))
fig.savefig(OUT + ".png", dpi=200)
print("saved")
