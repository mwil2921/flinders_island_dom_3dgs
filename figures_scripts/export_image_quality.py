"""Export per-image quality scores from a Metashape project to CSV.

Run inside Metashape Professional (Tools > Run Script), after Estimate
Image Quality has been run on the chunk. It reads the Image/Quality
metadata of each camera in the active chunk and writes one CSV row per
camera (label, file name, aligned flag, quality score, and a flag for
scores below the 0.5 cutoff), then prints a summary. Photos are flagged,
not removed (decision D8). The output folder must already exist.
FLINDERS_WIN_DATA (the Windows folder that holds the site folders) must be
set in the environment that runs Metashape. OUT_PATH is built for the
Castle Rock site; edit it before running for another site, as the script
takes no site argument.

Run from Metashape (Tools > Run Script) with the Castle Rock project open.

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import csv
import os
import statistics

import Metashape

OUT_PATH = os.path.join(os.environ["FLINDERS_WIN_DATA"], "Castle Rock",
                        "gsplat_input", "image_quality.csv")
CUTOFF = 0.5  # community convention; flag only, do not remove photos (D8)

chunk = Metashape.app.document.chunk

rows = []
for cam in chunk.cameras:
    aligned = cam.transform is not None
    quality = None
    try:
        quality = float(cam.meta["Image/Quality"])
    except (KeyError, TypeError, ValueError):
        quality = None
    rows.append({
        "label": cam.label,
        "file": os.path.basename(cam.photo.path) if cam.photo else "",
        "aligned": aligned,
        "quality": quality,
        "flagged_below_cutoff": (quality is not None and quality < CUTOFF),
    })

missing = [r for r in rows if r["quality"] is None]
if missing:
    print("WARNING: no quality value for %d cameras, e.g. %s"
          % (len(missing), missing[0]["label"]))
    try:
        print("Metadata keys available on the first camera:")
        for key in chunk.cameras[0].meta.keys():
            print("  ", key)
    except Exception as exc:
        print("Could not list metadata keys:", exc)

with open(OUT_PATH, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(
        fh, fieldnames=["label", "file", "aligned", "quality",
                        "flagged_below_cutoff"])
    writer.writeheader()
    writer.writerows(rows)

scores = [r["quality"] for r in rows if r["quality"] is not None]
aligned_scores = [r["quality"] for r in rows
                  if r["aligned"] and r["quality"] is not None]
print("Wrote %d rows to %s" % (len(rows), OUT_PATH))
if scores:
    print("Cameras with a quality score: %d" % len(scores))
    print("Min %.3f  Median %.3f  Max %.3f"
          % (min(scores), statistics.median(scores), max(scores)))
    print("Below %.2f: %d (%.1f%%)"
          % (CUTOFF, sum(s < CUTOFF for s in scores),
             100.0 * sum(s < CUTOFF for s in scores) / len(scores)))
print("Aligned cameras: %d of %d"
      % (sum(r["aligned"] for r in rows), len(rows)))
