"""Render the trained splat at the eight withheld camera poses.

Renders the 100% MCMC splat from castle_mcmc_s1 (ckpt_29999_rank0.pt, 30,000
steps) at the eight withheld Castle Rock poses, read from
$FLINDERS_ROOT/baseline_84_images.txt (same local frame as the splat). The
intrinsics are the Castle Rock pinhole values scaled by 1/4, giving 1404 x
1020 renders at the training resolution. Needs a CUDA GPU with torch and
gsplat. Writes one PNG per withheld photo to
$FLINDERS_ROOT/results/castle_mcmc_s1/withheld_renders.

Run from the project root:

    python3 pipeline/render_splat_castle.py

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
CKPT = ROOT + "/results/castle_mcmc_s1/ckpts/ckpt_29999_rank0.pt"
BASE = ROOT + "/baseline_84_images.txt"
OUT = ROOT + "/results/castle_mcmc_s1/withheld_renders"
WITHHELD = [
    "DJI_20251212125108_0010_D", "DJI_20251212125113_0020_D",
    "DJI_20251212125131_0030_D", "DJI_20251212125136_0040_D",
    "DJI_20251212125154_0050_D", "DJI_20251212125236_0060_D",
    "DJI_20251212125254_0070_D", "DJI_20251212125313_0080_D",
]
# Training intrinsics (full resolution 5620 x 4080, f 3717.3, principal point at centre), scaled by 1/4
W, H = 1404, 1020
FOCAL = 3718.51 / 4.0
CX, CY = 2809.0 / 4.0, 2040.0 / 4.0


def quat_to_matrix(w, x, y, z):
    """Convert a quaternion (w, x, y, z) to a 3 x 3 rotation matrix."""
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
        R = quat_to_matrix(*map(float, p[1:5]))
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
# N x 16 x 3
colors = torch.cat([ck["sh0"], ck["shN"]], dim=1).to(dev)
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
