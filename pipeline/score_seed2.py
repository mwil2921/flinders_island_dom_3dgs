"""Score the second-seed MCMC splats at the 100% training set.

Scores the seed-2 splat renders (GSPLAT_SEED=2, 100% runs) of both sites
against the withheld real photos, with the same rules as the 100% scoring
(D15): both methods at the training resolution, area averaging, PSNR and
SSIM on common-area pixels, full-frame LPIPS (AlexNet) with uncovered
pixels set to black. The mesh renders are the 100% held-out mesh renders,
which both seeds share. This is a stability check for the splat, separate
from the main results.

Reads:
    $FLINDERS_ROOT/castle_score/ and $FLINDERS_ROOT/score_in/
        (real photos, mesh renders, coverage masks)
    $FLINDERS_ROOT/results/<run>/withheld_renders/<photo>_splat.png
        for run castle_mcmc_s2 and stackys_mcmc_s2

Writes:
    $FLINDERS_ROOT/results/castle_mcmc_s2/scores.csv
    $FLINDERS_ROOT/results/stackys_mcmc_s2/scores.csv

Run from the project root (WSL, gsplat virtual environment):

    export FLINDERS_ROOT=/path/to/project_data
    python3 pipeline/score_seed2.py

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


ROOT = ROOT + ""
CASTLE_NAMES = [
    "DJI_20251212125108_0010_D", "DJI_20251212125113_0020_D",
    "DJI_20251212125131_0030_D", "DJI_20251212125136_0040_D",
    "DJI_20251212125154_0050_D", "DJI_20251212125236_0060_D",
    "DJI_20251212125254_0070_D", "DJI_20251212125313_0080_D",
]
STACKY_NAMES = [
    "DJI_20251213135627_0010_D", "DJI_20251213135644_0020_D",
    "DJI_20251213135701_0030_D", "DJI_20251213135717_0040_D",
    "DJI_20251213135741_0050_D", "DJI_20251213135752_0060_D",
    "DJI_20251213135802_0070_D", "DJI_20251213135813_0080_D",
    "DJI_20251213135836_0090_D", "DJI_20251213135846_0100_D",
    "DJI_20251213135856_0110_D", "DJI_20251213135907_0120_D",
    "DJI_20251213135918_0130_D", "DJI_20251213135928_0140_D",
    "DJI_20251213135950_0150_D",
]
RUNS = [
    ("castle_mcmc_s2", "castle_score", CASTLE_NAMES, 1404, 1020),
    ("stackys_mcmc_s2", "score_in", STACKY_NAMES, 1405, 1020),
]


def load_rgb(path, W, H):
    """Load an RGB image as float32 in [0, 1], resized to W x H if needed."""
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.BOX)
    return np.asarray(im).astype(np.float32) / 255.0


def load_mask(path, W, H):
    """Load a coverage mask as a boolean array (white pixels are covered)."""
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.BOX)
    return np.asarray(im).astype(np.float32)[..., 0] / 255.0 > 0.5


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


for run, real_dir, names, W, H in RUNS:
    mesh_dir = os.path.join(ROOT, real_dir)
    splat_dir = os.path.join(ROOT, "results", run, "withheld_renders")
    out_csv = os.path.join(ROOT, "results", run, "scores.csv")
    rows = []
    for n in names:
        real = load_rgb(os.path.join(ROOT, real_dir, n + "_real.jpg"), W, H)
        mesh = load_rgb(os.path.join(mesh_dir, n + "_mesh.png"), W, H)
        cov = load_mask(os.path.join(mesh_dir, n + "_mask.png"), W, H)
        splat = load_rgb(os.path.join(splat_dir, n + "_splat.png"), W, H)
        real_f, mesh_f, splat_f = (x * cov[..., None]
                                   for x in (real, mesh, splat))
        rows.append({
            "photo": n,
            "mesh_coverage": round(float(cov.mean()), 4),
            "mesh_psnr": round(psnr(mesh, real, cov), 2),
            "mesh_ssim": round(ssim_common(mesh, real, cov), 4),
            "mesh_lpips": round(lpips_full(mesh_f, real_f), 4),
            "splat_psnr": round(psnr(splat, real, cov), 2),
            "splat_ssim": round(ssim_common(splat, real, cov), 4),
            "splat_lpips": round(lpips_full(splat_f, real_f), 4),
        })
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("==", run, "(%d photos)" % len(rows))
    for k in ["mesh_coverage", "mesh_psnr", "mesh_ssim", "mesh_lpips",
              "splat_psnr", "splat_ssim", "splat_lpips"]:
        print("  %-14s %.4f" % (k, np.mean([r[k] for r in rows])))
    print("  saved", out_csv)
print("all subset scores finished")
