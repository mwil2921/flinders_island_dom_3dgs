"""Post hoc check: LPIPS over a fixed pixel set for every run.

Not the pre-set D15 metric. For every run, LPIPS (AlexNet, spatial) is
averaged over a FIXED pixel set per photo: the 100% mesh coverage mask for
that photo. Only the training set changes between runs, so the pixels are
the same for every run. This removes the effect of the changing common area
seen in score_lpips_common.py.

Two consequences to read with the output:

- Mesh subset renders have holes inside the fixed set (where the 100% mesh
  covered but the subset mesh does not). Those holes are rendered as black,
  so the subset mesh LPIPS includes a coverage penalty. Report it as such.
  The splat has no holes.
- AlexNet features spread over neighbouring pixels, so the fixed-set edge
  still sees some black fill.

Reads the real photos, mesh renders and masks for each site, and the splat
renders for each run. Writes one CSV per run and prints the means.

Reads:
    $FLINDERS_ROOT/castle_score/ and $FLINDERS_ROOT/score_in/
        (real photos, 100% mesh renders and masks)
    $FLINDERS_ROOT/subset_renders/<run>/ (subset mesh renders and masks)
    $FLINDERS_ROOT/results/<run>/withheld_renders/<photo>_splat.png

Writes:
    $FLINDERS_ROOT/results/<run>/scores_fixed_lpips.csv
    Existing outputs are not changed.

Run from the project root (WSL, gsplat virtual environment):

    export FLINDERS_ROOT=/path/to/project_data
    python3 pipeline/score_lpips_fixed.py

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

# (run label, subset mesh folder, real photo folder, 100% mesh folder for
# the fixed mask, names, W, H). The fixed mask is the 100% mesh mask of the
# same site (castle_score or score_in).
RUNS = [
    ("castle_mcmc_s1", "castle_score", "castle_score", "castle_score",
     CASTLE_NAMES, 1404, 1020),
    ("stackys_mcmc_s1", "score_in", "score_in", "score_in",
     STACKY_NAMES, 1405, 1020),
    ("castle_50_mcmc", "subset_renders/castle_50_mcmc", "castle_score",
     "castle_score", CASTLE_NAMES, 1404, 1020),
    ("castle_25_mcmc", "subset_renders/castle_25_mcmc", "castle_score",
     "castle_score", CASTLE_NAMES, 1404, 1020),
    ("stackys_50_mcmc", "subset_renders/stackys_50_mcmc", "score_in",
     "score_in", STACKY_NAMES, 1405, 1020),
    ("stackys_25_mcmc", "subset_renders/stackys_25_mcmc", "score_in",
     "score_in", STACKY_NAMES, 1405, 1020),
    ("castle_mcmc_s2", "castle_score", "castle_score", "castle_score",
     CASTLE_NAMES, 1404, 1020),
    ("stackys_mcmc_s2", "score_in", "score_in", "score_in",
     STACKY_NAMES, 1405, 1020),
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


loss_fn = lpips.LPIPS(net="alex", spatial=True, verbose=False)


def to_tensor(a):
    """Convert an HxWx3 array in [0, 1] to a 1x3xHxW tensor in [-1, 1]."""
    return torch.from_numpy(a).permute(2, 0, 1)[None] * 2 - 1


def lpips_map(a, b):
    """Return the per-pixel AlexNet LPIPS distance map between a and b."""
    with torch.no_grad():
        return loss_fn(to_tensor(a), to_tensor(b))[0, 0].numpy()


def lpips_fixed(a, b, mask):
    """Return the mean LPIPS over the pixels in mask.

    Raises RuntimeError if the distance map and mask shapes differ.
    """
    d = lpips_map(a, b)
    if d.shape != mask.shape:
        raise RuntimeError("LPIPS map %s does not match mask %s"
                           % (d.shape, mask.shape))
    return float(d[mask].mean())


FIELDS = ["photo", "fixed_pixels", "mesh_subset_coverage",
          "mesh_lpips_fixed", "splat_lpips_fixed"]

summary = []
for run, mesh_rel, real_rel, fixed_rel, names, W, H in RUNS:
    mesh_dir = os.path.join(ROOT, mesh_rel)
    real_dir = os.path.join(ROOT, real_rel)
    fixed_dir = os.path.join(ROOT, fixed_rel)
    splat_dir = os.path.join(ROOT, "results", run, "withheld_renders")
    out_csv = os.path.join(ROOT, "results", run, "scores_fixed_lpips.csv")
    rows = []
    for n in names:
        real = load_rgb(os.path.join(real_dir, n + "_real.jpg"), W, H)
        mesh = load_rgb(os.path.join(mesh_dir, n + "_mesh.png"), W, H)
        sub_cov = load_mask(os.path.join(mesh_dir, n + "_mask.png"), W, H)
        splat = load_rgb(os.path.join(splat_dir, n + "_splat.png"), W, H)
        fixed = load_mask(os.path.join(fixed_dir, n + "_mask.png"), W, H)
        rows.append({
            "photo": n,
            "fixed_pixels": round(float(fixed.mean()), 4),
            "mesh_subset_coverage": round(float(sub_cov[fixed].mean()), 4),
            "mesh_lpips_fixed": round(lpips_fixed(mesh, real, fixed), 4),
            "splat_lpips_fixed": round(lpips_fixed(splat, real, fixed), 4),
        })
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    means = {k: float(np.mean([r[k] for r in rows])) for k in FIELDS[1:]}
    summary.append((run, len(rows), means))
    print("==", run, "(%d photos)" % len(rows))
    for k in FIELDS[1:]:
        print("  %-22s %.4f" % (k, means[k]))
    print("  saved", out_csv)

print("\nsummary (mean over photos; fixed pixel set = 100% mesh mask per "
      "photo):")
print("%-18s %5s %12s %12s %12s"
      % ("run", "n", "mesh_cov_fix", "mesh_lpips", "splat_lpips"))
for run, n, m in summary:
    print("%-18s %5d %12.4f %12.4f %12.4f"
          % (run, n, m["mesh_subset_coverage"], m["mesh_lpips_fixed"],
             m["splat_lpips_fixed"]))
print("all fixed-set LPIPS scores finished")
