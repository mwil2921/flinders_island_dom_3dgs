"""Render the photogrammetric mesh at the withheld photo poses (Metashape).

Run inside Metashape Professional 2.2.0 (Tools > Run Script), on the HELD-OUT
working copy of the site project: the withheld cameras are disabled there, and
the depth maps and model were rebuilt without them. The script only reads the
project and writes render files; it does not save the project.

For each withheld photo it reads the camera pose from native_transforms.csv
(Metashape's own transforms from the ORIGINAL project, written by
dump_native_transforms.py), renders the textured mesh and its coverage mask at
full sensor resolution, and writes:

    <FLINDERS_WIN_DATA>/<site folder>/heldout/renders/<photo>_mesh.png
    <FLINDERS_WIN_DATA>/<site folder>/heldout/renders/<photo>_mask.png

The principal point is set to the calibration-report offsets for the site, as
recorded in the paper's methods (the corrected calibration). Set SITE below,
then run once for each site. Set TRAIN_CHECK to True once, to render one
training photo for comparison with its own image (see the shift test in
diagnostics/mesh_alignment_test.py).

Environment variable required: FLINDERS_WIN_DATA, the Windows folder that
holds the site folders ("Castle Rock" and "StackysBight").

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

import csv
import os

import Metashape

__author__ = "Mark Williams"

SITE = "CastleRock"  # "CastleRock" or "StackysBight"
TEST_ONE_ONLY = False  # render only the first withheld photo while checking
TRAIN_CHECK = False  # also render one training photo at its own pose

BASE = os.environ["FLINDERS_WIN_DATA"]

CONFIG = {
    "CastleRock": {
        "folder": "Castle Rock",
        "width": 5618, "height": 4080, "focal": 3718.51,
        "cx": -16.0515, "cy": -40.817,
        "train_photo": "DJI_20251212125049_0001_D.jpg",
        "withheld": [
            "DJI_20251212125108_0010_D", "DJI_20251212125113_0020_D",
            "DJI_20251212125131_0030_D", "DJI_20251212125136_0040_D",
            "DJI_20251212125154_0050_D", "DJI_20251212125236_0060_D",
            "DJI_20251212125254_0070_D", "DJI_20251212125313_0080_D",
        ],
    },
    "StackysBight": {
        "folder": "StackysBight",
        "width": 5620, "height": 4080, "focal": 3717.3,
        "cx": -16.5861, "cy": -39.0605,
        "train_photo": "DJI_20251213135611_0001_D.jpg",
        "withheld": [
            "DJI_20251213135627_0010_D", "DJI_20251213135644_0020_D",
            "DJI_20251213135701_0030_D", "DJI_20251213135717_0040_D",
            "DJI_20251213135741_0050_D", "DJI_20251213135752_0060_D",
            "DJI_20251213135802_0070_D", "DJI_20251213135813_0080_D",
            "DJI_20251213135836_0090_D", "DJI_20251213135846_0100_D",
            "DJI_20251213135856_0110_D", "DJI_20251213135907_0120_D",
            "DJI_20251213135918_0130_D", "DJI_20251213135928_0140_D",
            "DJI_20251213135950_0150_D",
        ],
    },
}


def load_transforms(path):
    """Read native_transforms.csv into {photo stem: Metashape.Matrix}."""
    table = {}
    with open(path, encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader)  # header row
        for row in reader:
            values = [float(x) for x in row[1:17]]
            table[row[0]] = Metashape.Matrix([
                values[0:4], values[4:8], values[8:12], values[12:16]])
    return table


def make_calibration(cfg):
    """Return the full-size pinhole calibration with the report offsets."""
    calib = Metashape.Calibration()
    calib.width = cfg["width"]
    calib.height = cfg["height"]
    calib.f = cfg["focal"]
    calib.cx = cfg["cx"]
    calib.cy = cfg["cy"]
    return calib


def render_pair(chunk, transform, calib, out_dir, stem):
    """Render the mesh and its coverage mask for one pose and save both."""
    image = chunk.model.renderImage(transform, calib)  # CHECK against API
    image.save(os.path.join(out_dir, stem + "_mesh.png"))
    mask = chunk.model.renderMask(transform, calib)  # CHECK against API
    mask.save(os.path.join(out_dir, stem + "_mask.png"))
    return image.width, image.height


def main():
    """Render every withheld view for SITE."""
    cfg = CONFIG[SITE]
    heldout = os.path.join(BASE, cfg["folder"], "heldout")
    transforms = load_transforms(os.path.join(heldout, "native_transforms.csv"))
    out_dir = os.path.join(heldout, "renders")
    os.makedirs(out_dir, exist_ok=True)
    chunk = Metashape.app.document.chunk
    calib = make_calibration(cfg)

    if TRAIN_CHECK:
        stem = os.path.splitext(cfg["train_photo"])[0]
        if stem in transforms:
            w, h = render_pair(chunk, transforms[stem], calib, out_dir,
                               stem + "_TRAINCHECK")
            print("train check rendered", cfg["train_photo"], w, "x", h)
        else:
            print("train check: no transform for", cfg["train_photo"])

    targets = cfg["withheld"][:1] if TEST_ONE_ONLY else cfg["withheld"]
    print(SITE, "rendering", len(targets), "withheld view(s)")
    for stem in targets:
        if stem not in transforms:
            print("missing transform for", stem)
            continue
        w, h = render_pair(chunk, transforms[stem], calib, out_dir, stem)
        print("rendered", stem, w, "x", h)
    print("done. renders in", out_dir)


main()
