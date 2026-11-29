"""Save Metashape's camera transforms from the ORIGINAL site project.

Run inside Metashape Professional 2.2.0 (Tools > Run Script) with the original
(not held-out) site project open. The script is read-only: it writes one CSV
and changes nothing in the project. The output is
<FLINDERS_WIN_DATA>/<site folder>/heldout/native_transforms.csv, which the
render scripts read. Each row is a camera label and its 4 x 4 transform in
Metashape's internal frame, the frame the held-out model was built in.

Set SITE to the site open in Metashape, then run once per site. The script
stops if the open project's name does not contain the site's project name,
so the wrong site cannot overwrite a file.

Environment variable required: FLINDERS_WIN_DATA, the Windows folder that
holds the site folders ("Castle Rock" and "StackysBight").

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

import os

import Metashape

__author__ = "Mark Williams"

SITE = "CastleRock"  # "CastleRock" or "StackysBight"

FOLDER = {"CastleRock": "Castle Rock", "StackysBight": "StackysBight"}
PROJECT_NAME = {"CastleRock": "Castle_Rock", "StackysBight": "Stackys_Bight"}

BASE = os.environ["FLINDERS_WIN_DATA"]
OUT = os.path.join(BASE, FOLDER[SITE], "heldout", "native_transforms.csv")

doc = Metashape.app.document
if PROJECT_NAME[SITE] not in os.path.basename(doc.path):
    raise SystemExit(
        "Open project is %r, but SITE is %r. Open the %s project, or change SITE."
        % (os.path.basename(doc.path), SITE, PROJECT_NAME[SITE]))

chunk = doc.chunk
os.makedirs(os.path.dirname(OUT), exist_ok=True)
written = 0
with open(OUT, "w", encoding="utf-8") as fh:
    labels = ["m%d%d" % (r, c) for r in range(4) for c in range(4)]
    fh.write("label," + ",".join(labels) + "\n")
    for cam in chunk.cameras:
        if cam.transform is None:
            continue
        matrix = cam.transform
        values = [matrix[r, c] for r in range(4) for c in range(4)]
        fh.write(cam.label + "," + ",".join("%.12f" % v for v in values) + "\n")
        written += 1
print("%s: wrote %d camera transforms to %s" % (SITE, written, OUT))
