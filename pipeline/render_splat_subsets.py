"""Render the subset and seed-2 splats at the withheld photo poses.

For six trained MCMC runs (castle_50_mcmc, castle_25_mcmc, castle_mcmc_s2,
stackys_50_mcmc, stackys_25_mcmc, stackys_mcmc_s2), renders the checkpoint
(30,000 steps, ckpt_29999_rank0.pt) from the withheld photo poses at the
training resolution (data factor 4), with the same settings as the 100%
runs. Castle Rock images are 1404 x 1020 and use baseline_84_images.txt.
Stacky's Bight images are 1405 x 1020 and use baseline_158_images.txt. Runs
whose checkpoint is missing are skipped.

Reads:
    $FLINDERS_ROOT/results/<run>/ckpts/ckpt_29999_rank0.pt
    $FLINDERS_ROOT/baseline_84_images.txt
    $FLINDERS_ROOT/baseline_158_images.txt

Writes:
    $FLINDERS_ROOT/results/<run>/withheld_renders/<photo>_splat.png

Run from the project root (WSL, gsplat virtual environment):

    export FLINDERS_ROOT=/path/to/project_data
    python3 pipeline/render_splat_subsets.py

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


ROOT = ROOT + ""
CASTLE_WITHHELD = [
    "DJI_20251212125108_0010_D", "DJI_20251212125113_0020_D",
    "DJI_20251212125131_0030_D", "DJI_20251212125136_0040_D",
    "DJI_20251212125154_0050_D", "DJI_20251212125236_0060_D",
    "DJI_20251212125254_0070_D", "DJI_20251212125313_0080_D",
]
STACKY_WITHHELD = [
    "DJI_20251213135627_0010_D", "DJI_20251213135644_0020_D",
    "DJI_20251213135701_0030_D", "DJI_20251213135717_0040_D",
    "DJI_20251213135741_0050_D", "DJI_20251213135752_0060_D",
    "DJI_20251213135802_0070_D", "DJI_20251213135813_0080_D",
    "DJI_20251213135836_0090_D", "DJI_20251213135846_0100_D",
    "DJI_20251213135856_0110_D", "DJI_20251213135907_0120_D",
    "DJI_20251213135918_0130_D", "DJI_20251213135928_0140_D",
    "DJI_20251213135950_0150_D",
]
CASTLE = dict(base="baseline_84_images.txt", withheld=CASTLE_WITHHELD,
              W=1404, H=1020,
              focal=3718.51 / 4.0, cx=2809.0 / 4.0, cy=2040.0 / 4.0)
STACKY = dict(base="baseline_158_images.txt", withheld=STACKY_WITHHELD,
              W=1405, H=1020,
              focal=3717.3 / 4.0, cx=2810.0 / 4.0, cy=2040.0 / 4.0)
RUNS = [
    ("castle_50_mcmc", CASTLE), ("castle_25_mcmc", CASTLE),
    ("castle_mcmc_s2", CASTLE),
    ("stackys_50_mcmc", STACKY), ("stackys_25_mcmc", STACKY),
    ("stackys_mcmc_s2", STACKY),
]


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


def read_poses(path, names):
    """Return {photo name: (R, t)} for the requested photos in a COLMAP
    images.txt file.
    """
    poses = {}
    lines = [line for line in open(path, encoding="utf-8")
             if line.strip() and not line.startswith("#")]
    for i in range(0, len(lines), 2):
        p = lines[i].split()
        if len(p) < 10:
            continue
        name = p[9].rsplit(".", 1)[0]
        if name in names:
            poses[name] = (quat_to_rot(*map(float, p[1:5])),
                           np.array(list(map(float, p[5:8]))))
    return poses


dev = torch.device("cuda")
for run, cfg in RUNS:
    ckpt = os.path.join(ROOT, "results", run, "ckpts", "ckpt_29999_rank0.pt")
    out = os.path.join(ROOT, "results", run, "withheld_renders")
    if not os.path.exists(ckpt):
        print("SKIP (no checkpoint):", ckpt)
        continue
    poses = read_poses(os.path.join(ROOT, cfg["base"]), cfg["withheld"])
    missing = [n for n in cfg["withheld"] if n not in poses]
    print(run, "withheld poses:", len(poses), "missing:", missing)
    ck = torch.load(ckpt, map_location="cpu")["splats"]
    means = ck["means"].to(dev)
    quats = F.normalize(ck["quats"], p=2, dim=-1).to(dev)
    scales = torch.exp(ck["scales"]).to(dev)
    opac = torch.sigmoid(ck["opacities"]).to(dev)
    colors = torch.cat([ck["sh0"], ck["shN"]], dim=1).to(dev)
    print(run, "splats:", means.shape[0])
    K = torch.tensor([[cfg["focal"], 0, cfg["cx"]],
                      [0, cfg["focal"], cfg["cy"]],
                      [0, 0, 1]],
                     dtype=torch.float32, device=dev)[None]
    os.makedirs(out, exist_ok=True)
    with torch.no_grad():
        for name in cfg["withheld"]:
            if name not in poses:
                continue
            R, t = poses[name]
            vm = np.eye(4)
            vm[:3, :3] = R
            vm[:3, 3] = t
            vm = torch.tensor(vm, dtype=torch.float32, device=dev)[None]
            img, _, _ = rasterization(means, quats, scales, opac, colors,
                                      vm, K, cfg["W"], cfg["H"],
                                      sh_degree=3, render_mode="RGB")
            arr = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(out, name + "_splat.png"))
    print("done:", run, "->", out)
print("all runs finished")
