"""Shift search on the splat renders, as a control for the mesh search.

Applies the same (dx, dy) search as mesh_alignment_test.py to the 3DGS
splat renders of the 15 Stacky's Bight withheld views (100% run, seed 1),
at 1405 x 1020, against the real photos. Splat renders cover the full
frame, so every pixel is a candidate for scoring. At a non-zero shift the
overlap excludes a border strip, so the pixels scored change with the
shift. If the splat shows no offset, the mesh render's camera convention
is the likely cause.

It reads <name>_real.jpg from FLINDERS_ROOT/score_in and <name>_splat.png
from FLINDERS_ROOT/results/stackys_mcmc_s1/withheld_renders, and prints a
table (photo, PSNR at zero shift, best dx, best dy, PSNR at best shift) to
standard output. FLINDERS_ROOT (the project data root) is required.
GSPLAT_ROOT is read but not used by this script.

Run from the project root:

    FLINDERS_ROOT=/path/to/data python3 diagnostics/splat_shift_control.py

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

IN = ROOT + "/score_in"
SPLAT = ROOT + "/results/stackys_mcmc_s1/withheld_renders"
W, H = 1405, 1020
R = 12
STEP = 2
NAMES = [
    "DJI_20251213135627_0010_D",
    "DJI_20251213135644_0020_D",
    "DJI_20251213135701_0030_D",
    "DJI_20251213135717_0040_D",
    "DJI_20251213135741_0050_D",
    "DJI_20251213135752_0060_D",
    "DJI_20251213135802_0070_D",
    "DJI_20251213135813_0080_D",
    "DJI_20251213135836_0090_D",
    "DJI_20251213135846_0100_D",
    "DJI_20251213135856_0110_D",
    "DJI_20251213135907_0120_D",
    "DJI_20251213135918_0130_D",
    "DJI_20251213135928_0140_D",
    "DJI_20251213135950_0150_D",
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


print("%-28s %-10s %-10s %-10s %-10s" % (
    "photo", "PSNR@0", "best dx", "best dy", "PSNR best"))
for n in NAMES:
    real = load(os.path.join(IN, n + "_real.jpg"))
    splat = load(os.path.join(SPLAT, n + "_splat.png"))
    full = np.ones((H, W), dtype=bool)
    base = psnr(splat, real, full)
    best = (base, 0, 0)
    for dy in range(-R, R + 1, STEP):
        for dx in range(-R, R + 1, STEP):
            ss = shift(splat, dx, dy)
            mk = shift(full[..., None].astype(np.float64), dx, dy)[..., 0] > 0.5
            common = full & mk
            if common.sum() < 1000:
                continue
            p = psnr(ss, real, common)
            if p > best[0]:
                best = (p, dx, dy)
    print("%-28s %-10.2f %-10d %-10d %-10.2f" % (
        n, base, best[1], best[2], best[0]))
