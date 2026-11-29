"""Post hoc check: LPIPS over the mesh-covered (common) area.

Not the pre-set D15 metric. Computes LPIPS (AlexNet) over the pixels covered
by the mesh (the common area), so that uncovered pixels do not enter the
average. The pre-set full-frame LPIPS (uncovered pixels set to black in the
real, mesh and splat images) is recomputed here as well, so the
reproduction can be checked against each run's existing scores.csv.

The common area per view is the mesh coverage mask (threshold > 0.5). The
splat has no uncovered pixels of its own, so the mesh mask is the common area
for both methods, as for PSNR and SSIM.

Caveat: AlexNet features spread over neighbouring pixels, so pixels just
inside the mask edge still see some black fill. Report this as a limitation
of the check.

Reads the real photos, mesh renders and masks for each site, and the splat
renders for each run. Writes one CSV per run and prints the means.

Reads:
    $FLINDERS_ROOT/castle_score/ and $FLINDERS_ROOT/score_in/
        (real photos, 100% mesh renders and masks)
    $FLINDERS_ROOT/subset_renders/<run>/ (subset mesh renders and masks)
    $FLINDERS_ROOT/results/<run>/withheld_renders/<photo>_splat.png

Writes:
    $FLINDERS_ROOT/results/<run>/scores_common_lpips.csv
    Existing scores.csv files are not changed.

Run from the project root (WSL, gsplat virtual environment):

    export FLINDERS_ROOT=/path/to/project_data
    python3 pipeline/score_lpips_common.py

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

# (run label, mesh render folder, real photo folder, splat run folder,
# photo names, W, H). Mesh and real folders follow the existing scorers:
# score_subsets.py reads subset_renders/<run> for the mesh; score_seed2.py
# reads the 100% mesh folders (the same held-out mesh for both seeds).
RUNS = [
    ("castle_mcmc_s1", "castle_score", "castle_score", "castle_mcmc_s1",
     CASTLE_NAMES, 1404, 1020),
    ("stackys_mcmc_s1", "score_in", "score_in", "stackys_mcmc_s1",
     STACKY_NAMES, 1405, 1020),
    ("castle_50_mcmc", "subset_renders/castle_50_mcmc", "castle_score",
     "castle_50_mcmc", CASTLE_NAMES, 1404, 1020),
    ("castle_25_mcmc", "subset_renders/castle_25_mcmc", "castle_score",
     "castle_25_mcmc", CASTLE_NAMES, 1404, 1020),
    ("stackys_50_mcmc", "subset_renders/stackys_50_mcmc", "score_in",
     "stackys_50_mcmc", STACKY_NAMES, 1405, 1020),
    ("stackys_25_mcmc", "subset_renders/stackys_25_mcmc", "score_in",
     "stackys_25_mcmc", STACKY_NAMES, 1405, 1020),
    ("castle_mcmc_s2", "castle_score", "castle_score", "castle_mcmc_s2",
     CASTLE_NAMES, 1404, 1020),
    ("stackys_mcmc_s2", "score_in", "score_in", "stackys_mcmc_s2",
     STACKY_NAMES, 1405, 1020),
]


def load_rgb(path, W, H):
    """Load an RGB image as float32 in [0, 1], resized to W x H if needed."""
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.BOX)   # area averaging, as in the scorers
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
        d = loss_fn(to_tensor(a), to_tensor(b))[0, 0].numpy()
    return d


def lpips_full_black_fill(a, b, mask):
    """Return the full-frame LPIPS with uncovered pixels set to black.

    This is the pre-set D15 rule: uncovered pixels are black in both images.
    """
    d = lpips_map(a * mask[..., None], b * mask[..., None])
    return float(d.mean())


def lpips_common(a, b, mask):
    """Return the mean LPIPS over the covered pixels only (post hoc check).

    Raises RuntimeError if the distance map and mask shapes differ.
    """
    d = lpips_map(a, b)
    if d.shape != mask.shape:
        raise RuntimeError("LPIPS map %s does not match mask %s"
                           % (d.shape, mask.shape))
    return float(d[mask].mean())


FIELDS = ["photo", "mesh_coverage",
          "mesh_lpips_full", "splat_lpips_full",
          "mesh_lpips_common", "splat_lpips_common"]

summary = []
for run, mesh_rel, real_rel, splat_run, names, W, H in RUNS:
    mesh_dir = os.path.join(ROOT, mesh_rel)
    real_dir = os.path.join(ROOT, real_rel)
    splat_dir = os.path.join(ROOT, "results", splat_run, "withheld_renders")
    out_csv = os.path.join(ROOT, "results", splat_run,
                           "scores_common_lpips.csv")
    rows = []
    for n in names:
        real = load_rgb(os.path.join(real_dir, n + "_real.jpg"), W, H)
        mesh = load_rgb(os.path.join(mesh_dir, n + "_mesh.png"), W, H)
        cov = load_mask(os.path.join(mesh_dir, n + "_mask.png"), W, H)
        splat = load_rgb(os.path.join(splat_dir, n + "_splat.png"), W, H)
        rows.append({
            "photo": n,
            "mesh_coverage": round(float(cov.mean()), 4),
            "mesh_lpips_full": round(lpips_full_black_fill(mesh, real, cov),
                                     4),
            "splat_lpips_full": round(lpips_full_black_fill(splat, real, cov),
                                      4),
            "mesh_lpips_common": round(lpips_common(mesh, real, cov), 4),
            "splat_lpips_common": round(lpips_common(splat, real, cov), 4),
        })
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    means = {k: float(np.mean([r[k] for r in rows])) for k in FIELDS[1:]}
    summary.append((run, len(rows), means))
    print("==", run, "(%d photos)" % len(rows))
    for k in FIELDS[1:]:
        print("  %-18s %.4f" % (k, means[k]))
    print("  saved", out_csv)

print("\nsummary (mean over photos):")
print("%-18s %5s %9s %9s %9s %9s"
      % ("run", "n", "mesh_full", "splat_full", "mesh_cmn", "splat_cmn"))
for run, n, m in summary:
    print("%-18s %5d %9.4f %9.4f %9.4f %9.4f"
          % (run, n, m["mesh_lpips_full"], m["splat_lpips_full"],
             m["mesh_lpips_common"], m["splat_lpips_common"]))
print("all common-area LPIPS scores finished")
