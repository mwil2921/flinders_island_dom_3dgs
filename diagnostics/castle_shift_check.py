"""Shift search on the corrected Castle Rock mesh renders.

Diagnostic for the mesh principal-point correction (decision D15). Each
mesh render is compared with its real photo at the training resolution
(1404 x 1020). For each photo the script reports PSNR at zero shift and at
the best (dx, dy) shift on a +/-12 px grid with a 2 px step. The coverage
mask is shifted with the render, and shifts with fewer than 1000 common
pixels are skipped. Reported scores are not shifted.

It reads <name>_real.jpg, <name>_mesh.png and <name>_mask.png for the eight
withheld photos 0010 to 0080 from FLINDERS_ROOT/castle_score, and prints a
table (photo, PSNR at zero shift, best dx, best dy, PSNR at best shift,
coverage) to standard output. FLINDERS_ROOT (the project data root) is
required. GSPLAT_ROOT is read but not used by this script.

Run from the project root:

    FLINDERS_ROOT=/path/to/data python3 diagnostics/castle_shift_check.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import os

import numpy as np
from PIL import Image

ROOT = os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = os.environ.get("GSPLAT_ROOT", "")

D = ROOT + "/castle_score"
W, H = 1404, 1020
R, STEP = 12, 2
NAMES = [
    "DJI_20251212125108_0010_D",
    "DJI_20251212125113_0020_D",
    "DJI_20251212125131_0030_D",
    "DJI_20251212125136_0040_D",
    "DJI_20251212125154_0050_D",
    "DJI_20251212125236_0060_D",
    "DJI_20251212125254_0070_D",
    "DJI_20251212125313_0080_D",
]


def load(path):
    """Load an image as a float RGB array scaled to [0, 1].

    The image is resized to (W, H) with box filtering if its size differs.
    """
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.BOX)
    return np.asarray(im).astype(np.float64) / 255.0


def shift(img, dx, dy):
    """Translate an array by (dx, dy) pixels, filling the gap with zeros.

    Positive dx moves content right and positive dy moves it down.
    """
    out = np.zeros_like(img)
    ys = slice(max(dy, 0), H + min(dy, 0))
    yd = slice(max(-dy, 0), H + min(-dy, 0))
    xs = slice(max(dx, 0), W + min(dx, 0))
    xd = slice(max(-dx, 0), W + min(-dx, 0))
    out[ys, xs] = img[yd, xd]
    return out


def psnr(a, b, m):
    """Return the PSNR in dB over the pixels selected by mask m.

    The peak value is 1 and the MSE is floored at 1e-12.
    """
    mse = np.mean((a[m] - b[m]) ** 2)
    return 10 * np.log10(1.0 / max(mse, 1e-12))


print("%-28s %-10s %-10s %-10s %-10s %-10s" % (
    "photo", "PSNR@0", "best dx", "best dy", "PSNR best", "coverage"))
for n in NAMES:
    real = load(os.path.join(D, n + "_real.jpg"))
    mesh = load(os.path.join(D, n + "_mesh.png"))
    mask_img = Image.open(os.path.join(D, n + "_mask.png"))
    mask = np.asarray(
        mask_img.convert("RGB").resize((W, H), Image.BOX))[..., 0] / 255.0 > 0.5
    base = psnr(mesh, real, mask)
    best = (base, 0, 0)
    for dy in range(-R, R + 1, STEP):
        for dx in range(-R, R + 1, STEP):
            ms = shift(mesh, dx, dy)
            mk = shift(mask[..., None].astype(np.float64), dx, dy)[..., 0] > 0.5
            common = mask & mk
            if common.sum() < 1000:
                continue
            p = psnr(ms, real, common)
            if p > best[0]:
                best = (p, dx, dy)
    print("%-28s %-10.2f %-10d %-10d %-10.2f %-10.3f" % (
        n, base, best[1], best[2], best[0], mask.mean()))
