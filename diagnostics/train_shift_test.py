"""Shift search on one training photo rendered with its native pose.

Diagnostic control for the shift search in mesh_alignment_test.py. The
same (dx, dy) search is applied to training photo 0001, rendered from its
native Metashape pose with the pinhole calibration, at 1405 x 1020 (the
resolution used for the Stacky's Bight scoring, decision log D15). If this
photo shows the same offset as the withheld views, the problem is in the
render setup rather than in the held-out views.

It reads train0001_real.jpg, train0001_mesh.png and train0001_mask.png from
FLINDERS_ROOT/train_test, and prints the PSNR at zero shift, the best shift
with its PSNR and gain, and the mesh coverage to standard output.
FLINDERS_ROOT (the project data root) is required. GSPLAT_ROOT is read but
not used by this script.

Run from the project root:

    FLINDERS_ROOT=/path/to/data python3 diagnostics/train_shift_test.py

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

D = ROOT + "/train_test"
W, H = 1405, 1020
R = 12
STEP = 2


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


real = load(D + "/train0001_real.jpg")
mesh = load(D + "/train0001_mesh.png")
mask_img = Image.open(D + "/train0001_mask.png")
mask = np.asarray(
    mask_img.convert("RGB").resize((W, H), Image.BOX))[..., 0] / 255.0 > 0.5
base = psnr(mesh, real, mask)
best = (base, 0, 0)
grid = {}
for dy in range(-R, R + 1, STEP):
    for dx in range(-R, R + 1, STEP):
        ms = shift(mesh, dx, dy)
        mk = shift(mask[..., None].astype(np.float64), dx, dy)[..., 0] > 0.5
        common = mask & mk
        if common.sum() < 1000:
            continue
        p = psnr(ms, real, common)
        grid[(dx, dy)] = p
        if p > best[0]:
            best = (p, dx, dy)
print("training photo 0001, native pose, pinhole calibration")
print("PSNR at zero shift: %.2f" % base)
print("best shift (dx, dy): (%d, %d), PSNR %.2f, gain %.2f dB" % (
    best[1], best[2], best[0], best[0] - base))
print("coverage of the mesh on this photo: %.3f" % mask.mean())
