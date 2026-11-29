"""Score the Stacky's Bight 100% splat and mesh against the withheld photos.

Compares the photogrammetric mesh render and the splat render of each of
the 15 withheld Stacky's Bight photos with the real photo, following the pre-set rule.
Both methods are rendered at the training resolution (1405 x 1020), and the
real photos and renders are downscaled with area averaging. PSNR and SSIM
are computed on the common-area pixels (covered by the mesh). LPIPS
(AlexNet) is computed on the full frame, with uncovered pixels set to black
in all three images. Prints the per-photo values and the means, and writes
a CSV.

Reads:
    $FLINDERS_ROOT/score_in/<photo>_real.jpg, _mesh.png, _mask.png
    $FLINDERS_ROOT/results/stackys_mcmc_s1/withheld_renders/<photo>_splat.png

Writes:
    $FLINDERS_ROOT/results/stackys_mcmc_s1/scores.csv

Run from the project root (WSL, gsplat virtual environment):

    export FLINDERS_ROOT=/path/to/project_data
    python3 pipeline/score_withheld.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""
__author__ = "Mark Williams"

import csv
import os

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = os.environ.get("GSPLAT_ROOT", "")

IN = ROOT + "/score_in"
SPLAT = ROOT + "/results/stackys_mcmc_s1/withheld_renders"
OUT = ROOT + "/results/stackys_mcmc_s1/scores.csv"
W, H = 1405, 1020
NAMES = [
    "DJI_20251213135627_0010_D", "DJI_20251213135644_0020_D",
    "DJI_20251213135701_0030_D", "DJI_20251213135717_0040_D",
    "DJI_20251213135741_0050_D", "DJI_20251213135752_0060_D",
    "DJI_20251213135802_0070_D", "DJI_20251213135813_0080_D",
    "DJI_20251213135836_0090_D", "DJI_20251213135846_0100_D",
    "DJI_20251213135856_0110_D", "DJI_20251213135907_0120_D",
    "DJI_20251213135918_0130_D", "DJI_20251213135928_0140_D",
    "DJI_20251213135950_0150_D",
]


def load_rgb(path):
    """Load an RGB image as float32 in [0, 1], resized to W x H if needed."""
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.BOX)   # area averaging
    return np.asarray(im).astype(np.float32) / 255.0


def load_mask(path):
    """Load a coverage mask as a boolean array (white pixels are covered)."""
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.BOX)
    m = np.asarray(im).astype(np.float32)[..., 0] / 255.0
    return m > 0.5


def psnr(a, b, mask):
    """Return the PSNR in dB between a and b over the pixels in mask."""
    mse = np.mean((a[mask] - b[mask]) ** 2)
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def ssim_common(a, b, mask):
    """Return the mean SSIM of a and b over the pixels in mask."""
    _, smap = structural_similarity(a, b, channel_axis=-1, data_range=1.0,
                                    full=True)
    return float(smap.mean(axis=-1)[mask].mean())


loss_fn = lpips.LPIPS(net="alex", verbose=False)


def lpips_full(a, b):
    """Return the AlexNet LPIPS distance between a and b (full frame)."""
    ta = torch.from_numpy(a).permute(2, 0, 1)[None] * 2 - 1
    tb = torch.from_numpy(b).permute(2, 0, 1)[None] * 2 - 1
    with torch.no_grad():
        return float(loss_fn(ta, tb).item())


rows = []
for n in NAMES:
    real = load_rgb(os.path.join(IN, n + "_real.jpg"))
    mesh = load_rgb(os.path.join(IN, n + "_mesh.png"))
    cov = load_mask(os.path.join(IN, n + "_mask.png"))
    splat = load_rgb(os.path.join(SPLAT, n + "_splat.png"))
    # Uncovered pixels set to black in all three images (LPIPS rule)
    real_f = real * cov[..., None]
    mesh_f = mesh * cov[..., None]
    splat_f = splat * cov[..., None]
    row = {
        "photo": n,
        "mesh_coverage": round(float(cov.mean()), 4),
        "mesh_psnr": round(psnr(mesh, real, cov), 2),
        "mesh_ssim": round(ssim_common(mesh, real, cov), 4),
        "mesh_lpips": round(lpips_full(mesh_f, real_f), 4),
        "splat_psnr": round(psnr(splat, real, cov), 2),
        "splat_ssim": round(ssim_common(splat, real, cov), 4),
        "splat_lpips": round(lpips_full(splat_f, real_f), 4),
    }
    rows.append(row)
    print(row)

with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print("\nmean over 15 photos:")
for k in ["mesh_coverage", "mesh_psnr", "mesh_ssim", "mesh_lpips",
          "splat_psnr", "splat_ssim", "splat_lpips"]:
    print("  %-14s %.4f" % (k, np.mean([r[k] for r in rows])))
print("saved", OUT)
