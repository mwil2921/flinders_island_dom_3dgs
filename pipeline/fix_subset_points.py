"""Filter the points3D.txt of the four subset folders to the subset photos.

For each run (castle_50, castle_25, stackys_50, stackys_25), the subset
photos are the image records in $FLINDERS_ROOT/subsets/<run>/sparse/0/
images.txt whose names end in .jpg or .jpeg. Points are read from the 100%
points3D.txt of the site, and only the track entries that refer to subset
photos are kept; points left with no entries are dropped. The file is
overwritten for each run, and a line per run gives the points kept and the
subset photo count. The trainer looks up every image a point refers to, so
references to removed photos must go.

Run from the project root:

    python3 pipeline/fix_subset_points.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import os

ROOT = os.environ["FLINDERS_ROOT"]


ROOT = ROOT + "/subsets"
for run in ["castle_50", "castle_25", "stackys_50", "stackys_25"]:
    folder = os.path.join(ROOT, run, "sparse", "0")
    kept_ids = set()
    for line in open(os.path.join(folder, "images.txt"), encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if len(p) >= 10 and p[9].lower().endswith((".jpg", ".jpeg")):
            kept_ids.add(int(p[0]))
    out = []
    npts = 0
    if run.startswith("castle"):
        src_points = ROOT + "/castle_100/sparse/0/points3D.txt"
    else:
        src_points = ROOT + "/stackys_100/sparse/0/points3D.txt"
    for line in open(src_points, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        head = p[:8]
        track = p[8:]
        pairs = [(int(track[i]), int(track[i + 1]))
                 for i in range(0, len(track), 2)]
        kept = [pr for pr in pairs if pr[0] in kept_ids]
        if not kept:
            continue
        out.append(" ".join(head + [str(x) for pr in kept for x in pr]))
        npts += 1
    with open(os.path.join(folder, "points3D.txt"), "w",
              encoding="utf-8") as fh:
        fh.write("# 3D point list (subset %s, filtered to subset images)\n"
                 % run)
        fh.write("\n".join(out) + "\n")
    print("%s: %d points kept, %d subset images"
          % (run, npts, len(kept_ids)))
