"""Build the 50% and 25% subset meshes in Metashape, one project at a time.

For each subset, the script opens a writable local copy of the held-out
project, keeps only that subset's training cameras enabled, deletes the
held-out depth maps and model, and rebuilds the depth maps, model and texture
with the settings in the methods (depth maps at High with mild filtering;
high face count; interpolation enabled; 8,192 x 8,192 texture). It then
exports the model as OBJ and saves the project copy.

Run from Metashape's command line, so the batch runs unattended:

    "C:\\Program Files\\Agisoft\\Metashape Pro\\metashape.exe" -r pipeline\\metashape_build_subsets.py

Environment variables required:
    FLINDERS_WIN_DATA     the Windows folder that holds the site folders
    FLINDERS_MS_PROJECTS  a writable local folder holding copies of the held-out
                          projects, named "Castle_Rock_heldout_<pct>.psx" and
                          "Stackys_Bight_heldout_<pct>.psx" (pct is 50 or 25)

The subset order files are in <FLINDERS_WIN_DATA>/<site folder>/heldout/subset_order_seed1.txt,
and the output goes to <FLINDERS_WIN_DATA>/<site folder>/heldout/subsets/<subset>/.
A log is appended to <FLINDERS_WIN_DATA>/scripts/metashape_batch_log.txt.

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

import math
import os
import sys
import traceback

import Metashape

__author__ = "Mark Williams"

BASE = os.environ["FLINDERS_WIN_DATA"]
PROJECTS = os.environ["FLINDERS_MS_PROJECTS"]
LOG = os.path.join(BASE, "scripts", "metashape_batch_log.txt")

RUNS = [
    # (project copy, subset name, site folder)
    ("Castle_Rock_heldout_50.psx", "castle_50", "Castle Rock"),
    ("Castle_Rock_heldout_25.psx", "castle_25", "Castle Rock"),
    ("Stackys_Bight_heldout_50.psx", "stackys_50", "StackysBight"),
    ("Stackys_Bight_heldout_25.psx", "stackys_25", "StackysBight"),
]


def log(message):
    """Print a message and append it to the batch log."""
    print(message)
    sys.stdout.flush()
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(message + "\n")


def subset_labels(order_file, subset):
    """Return the camera labels in the subset, from the seed-1 order file."""
    with open(order_file, encoding="utf-8") as fh:
        order = [line.split("\t")[1].strip() for line in fh
                 if line.strip() and not line.startswith("#")]
    if subset.endswith("_50"):
        n = math.ceil(len(order) / 2.0)
    else:
        n = math.ceil(len(order) / 4.0)
    return set(os.path.splitext(name)[0] for name in order[:n])


def clear_held_out_outputs(chunk, subset):
    """Delete every existing depth map set and model in the chunk."""
    removed = 0
    for attr in ("depth_maps_sets", "models"):
        items = list(getattr(chunk, attr, []) or [])
        if items:
            chunk.remove(items)
            removed += len(items)
    log("%s: removed %d held-out depth map set(s) or model(s)" % (subset, removed))
    if chunk.depth_maps is not None or chunk.model is not None:
        raise RuntimeError("held-out depth maps or model are still present; stop and check")


def run_one(project_name, subset, site_folder):
    """Build one subset mesh and save its project copy."""
    path = os.path.join(PROJECTS, project_name)
    heldout = os.path.join(BASE, site_folder, "heldout")
    order_file = os.path.join(heldout, "subset_order_seed1.txt")
    out_dir = os.path.join(heldout, "subsets", subset)

    log("=== %s: opening %s" % (subset, path))
    if not os.path.exists(path):
        raise RuntimeError("project copy not found: %s" % path)
    doc = Metashape.Document()
    doc.open(path)
    chunk = doc.chunk

    keep = subset_labels(order_file, subset)
    for cam in chunk.cameras:
        cam.enabled = cam.label in keep
    enabled = sum(1 for cam in chunk.cameras if cam.enabled)
    log("%s: enabled cameras %d (expected %d)" % (subset, enabled, len(keep)))
    if enabled != len(keep):
        raise RuntimeError("enabled camera count does not match the subset")

    clear_held_out_outputs(chunk, subset)

    # Depth maps at High (downscale 2) with mild filtering, as in the methods.
    chunk.buildDepthMaps(downscale=2, filter_mode=Metashape.MildFiltering)
    log("%s: depth maps done" % subset)
    chunk.buildModel(source_data=Metashape.DepthMapsData,
                     surface_type=Metashape.Arbitrary,
                     face_count=Metashape.HighFaceCount,
                     interpolation=Metashape.EnabledInterpolation,
                     vertex_colors=True)
    log("%s: model done" % subset)
    doc.save()

    chunk.buildUV(page_count=1, texture_size=8192)
    chunk.buildTexture(blending_mode=Metashape.MosaicBlending, texture_size=8192,
                       fill_holes=True, ghosting_filter=True)
    log("%s: texture done" % subset)

    os.makedirs(out_dir, exist_ok=True)
    out_obj = os.path.join(out_dir, subset + "_model.obj")
    chunk.exportModel(out_obj, binary=False, save_texture=True,
                      texture_format=Metashape.ImageFormatJPEG,
                      precision=6, colors_rgb_8bit=True)
    log("%s: exported %s" % (subset, out_obj))
    doc.save()
    log("%s: project saved" % subset)


for project_name, subset, site_folder in RUNS:
    try:
        run_one(project_name, subset, site_folder)
        log("=== %s: complete" % subset)
    except Exception:
        log("=== %s: FAILED" % subset)
        log(traceback.format_exc())
        log("continuing with the next project")

log("batch finished")
