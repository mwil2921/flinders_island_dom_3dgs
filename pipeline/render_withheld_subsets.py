"""Render the subset meshes at the withheld photo poses (Metashape).

Run inside Metashape Professional 2.2.0 (Tools > Run Script), after the subset
projects have been built and saved locally. For each subset run (castle 50%
and 25%, stackys 50% and 25%) it opens the subset project, renders the withheld
views with the held-out native transforms and the corrected calibration
offsets, and writes the renders and masks to:

    <FLINDERS_WIN_DATA>/<site folder>/heldout/subsets/<run>/renders/

The projects are not saved. A log of each run is appended to
<FLINDERS_WIN_DATA>/scripts/metashape_render_log.txt.

Environment variables required:
    FLINDERS_WIN_DATA   the Windows folder that holds the site folders
    FLINDERS_MS_PROJECTS  the local folder holding the subset projects, named
                          "Castle_Rock_heldout_<pct>.psx" and
                          "Stackys_Bight_heldout_<pct>.psx", where <pct> is 50 or 25

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

import csv
import os
import traceback

import Metashape

__author__ = "Mark Williams"

BASE = os.environ["FLINDERS_WIN_DATA"]
PROJECTS = os.environ["FLINDERS_MS_PROJECTS"]
LOG = os.path.join(BASE, "scripts", "metashape_render_log.txt")

SITES = {
    "castle": {
        "folder": "Castle Rock",
        "project": os.path.join(PROJECTS, "Castle_Rock_heldout_%s.psx"),
        "width": 5618, "height": 4080, "focal": 3718.51,
        "cx": -16.0515, "cy": -40.817,
        "withheld": [
            "DJI_20251212125108_0010_D", "DJI_20251212125113_0020_D",
            "DJI_20251212125131_0030_D", "DJI_20251212125136_0040_D",
            "DJI_20251212125154_0050_D", "DJI_20251212125236_0060_D",
            "DJI_20251212125254_0070_D", "DJI_20251212125313_0080_D",
        ],
    },
    "stackys": {
        "folder": "StackysBight",
        "project": os.path.join(PROJECTS, "Stackys_Bight_heldout_%s.psx"),
        "width": 5620, "height": 4080, "focal": 3717.3,
        "cx": -16.5861, "cy": -39.0605,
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

RUNS = [
    ("castle", "castle_50", "50"),
    ("castle", "castle_25", "25"),
    ("stackys", "stackys_50", "50"),
    ("stackys", "stackys_25", "25"),
]


def log(message):
    """Print a message and append it to the run log."""
    print(message)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(message + "\n")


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


def render_run(site, subset, pct):
    """Open one subset project and render its withheld views."""
    cfg = SITES[site]
    heldout = os.path.join(BASE, cfg["folder"], "heldout")
    transforms = load_transforms(os.path.join(heldout, "native_transforms.csv"))
    out_dir = os.path.join(heldout, "subsets", subset, "renders")
    os.makedirs(out_dir, exist_ok=True)

    doc = Metashape.Document()
    doc.open(cfg["project"] % pct)
    chunk = doc.chunk

    calib = Metashape.Calibration()
    calib.width = cfg["width"]
    calib.height = cfg["height"]
    calib.f = cfg["focal"]
    calib.cx = cfg["cx"]
    calib.cy = cfg["cy"]

    for stem in cfg["withheld"]:
        if stem not in transforms:
            log("%s: no transform for %s" % (subset, stem))
            continue
        image = chunk.model.renderImage(transforms[stem], calib)  # CHECK API
        image.save(os.path.join(out_dir, stem + "_mesh.png"))
        mask = chunk.model.renderMask(transforms[stem], calib)  # CHECK API
        mask.save(os.path.join(out_dir, stem + "_mask.png"))
        log("%s: rendered %s" % (subset, stem))


for site, subset, pct in RUNS:
    try:
        log("=== %s: rendering withheld views" % subset)
        render_run(site, subset, pct)
        log("=== %s: complete" % subset)
    except Exception:
        log("=== %s: FAILED" % subset)
        log(traceback.format_exc())

log("render batch finished")
