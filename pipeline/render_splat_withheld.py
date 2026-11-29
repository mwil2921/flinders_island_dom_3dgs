"""Render the Stacky's Bight 100% splat at the withheld photo poses.

Renders the trained MCMC splat checkpoint (30,000 steps, ckpt_29999) from
the 15 withheld Stacky's Bight photo poses. Images are rendered at the
training resolution (data factor 4), 1405 x 1020 pixels, with pinhole
intrinsics scaled by 1/4. Poses come from the baseline COLMAP export (local
frame, the same frame as the splat). Writes one PNG per withheld photo.

Reads:
    $FLINDERS_ROOT/results/stackys_mcmc_s1/ckpts/ckpt_29999_rank0.pt
    $FLINDERS_ROOT/baseline_158_images.txt

Writes:
    $FLINDERS_ROOT/results/stackys_mcmc_s1/withheld_renders/<photo>_splat.png

Run from the project root (WSL, gsplat virtual environment):

    export FLINDERS_ROOT=/path/to/project_data
    python3 pipeline/render_splat_withheld.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""
__author__ = "Mark Williams"

import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat.rendering import rasterization

ROOT = os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = os.environ.get("GSPLAT_ROOT", "")

CKPT = ROOT + "/results/stackys_mcmc_s1/ckpts/ckpt_29999_rank0.pt"
BASE = ROOT + "/baseline_158_images.txt"
OUT = ROOT + "/results/stackys_mcmc_s1/withheld_renders"
WITHHELD = [
    "DJI_20251213135627_0010_D", "DJI_20251213135644_0020_D",
    "DJI_20251213135701_0030_D", "DJI_20251213135717_0040_D",
    "DJI_20251213135741_0050_D", "DJI_20251213135752_0060_D",
    "DJI_20251213135802_0070_D", "DJI_20251213135813_0080_D",
    "DJI_20251213135836_0090_D", "DJI_20251213135846_0100_D",
    "DJI_20251213135856_0110_D", "DJI_20251213135907_0120_D",
    "DJI_20251213135918_0130_D", "DJI_20251213135928_0140_D",
    "DJI_20251213135950_0150_D",
]
# Training intrinsics (full resolution 5620 x 4080, f 3717.3, principal
# point at centre), scaled by 1/4
W, H = 1405, 1020
FOCAL = 3717.3 / 4.0
CX, CY = 2810.0 / 4.0, 2040.0 / 4.0


def quat_to_rot(w, x, y, z):
    """Return the 3x3 rotation matrix for a quaternion (w, x, y, z).

    The quaternion is normalised first, so it need not be unit length.
    """
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


poses = {}
lines = [line for line in open(BASE, encoding="utf-8")
         if line.strip() and not line.startswith("#")]
for i in range(0, len(lines), 2):
    p = lines[i].split()
    if len(p) < 10:
        continue
    name = p[9].rsplit(".", 1)[0]
    if name in WITHHELD:
        R = quat_to_rot(*map(float, p[1:5]))
        t = np.array(list(map(float, p[5:8])))
        poses[name] = (R, t)
missing = [n for n in WITHHELD if n not in poses]
print("withheld poses found:", len(poses), "missing:", missing)

dev = torch.device("cuda")
ck = torch.load(CKPT, map_location="cpu")["splats"]
means = ck["means"].to(dev)
quats = F.normalize(ck["quats"], p=2, dim=-1).to(dev)
scales = torch.exp(ck["scales"]).to(dev)
opac = torch.sigmoid(ck["opacities"]).to(dev)
colors = torch.cat([ck["sh0"], ck["shN"]], dim=1).to(dev)  # N x 16 x 3
print("splats:", means.shape[0], "SH coefficients:", colors.shape[1])

K = torch.tensor([[FOCAL, 0, CX], [0, FOCAL, CY], [0, 0, 1]],
                 dtype=torch.float32, device=dev)[None]
os.makedirs(OUT, exist_ok=True)
with torch.no_grad():
    for name in WITHHELD:
        if name not in poses:
            continue
        R, t = poses[name]
        viewmat = np.eye(4)
        viewmat[:3, :3] = R
        viewmat[:3, 3] = t
        vm = torch.tensor(viewmat, dtype=torch.float32, device=dev)[None]
        out, alpha, _ = rasterization(
            means, quats, scales, opac, colors, vm, K, W, H,
            sh_degree=3, render_mode="RGB")
        img = (out[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(OUT, name + "_splat.png"))
        print("rendered", name, img.shape)
print("done:", OUT)
