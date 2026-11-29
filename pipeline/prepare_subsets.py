"""Build the 50% and 25% training subsets for each site (D7).

For each site (castle, stackys) and subset size (50%, 25%), creates
$FLINDERS_ROOT/subsets/<site>_<pct>. Its sparse/0/images.txt keeps only the
records of the subset photos, and its cameras.txt and points3D.txt are full
copies from the 100% set. Its images/ and images_4/ folders hold copies of
the subset photos. The subset is the first ceil(n / 2) or ceil(n / 4) names
of <site>_subset_order.txt, which make_subset_order.py writes. A line per
subset gives the count, the records kept and the folder.

Run from the project root:

    python3 pipeline/prepare_subsets.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import math
import os
import shutil

ROOT = os.environ["FLINDERS_ROOT"]


SITES = {
    "castle": {"src": ROOT + "/castle_100",
               "order": ROOT + "/castle_subset_order.txt"},
    "stackys": {"src": ROOT + "/stackys_100",
                "order": ROOT + "/stackys_subset_order.txt"},
}
ROOT = ROOT + ""

for site, cfg in SITES.items():
    order = [line.split("\t")[1].strip()
             for line in open(cfg["order"], encoding="utf-8")
             if line.strip() and not line.startswith("#")]
    n = len(order)
    for pct, count in (("50", math.ceil(n / 2)), ("25", math.ceil(n / 4))):
        subset = order[:count]
        keep = set(subset)
        dst = os.path.join(ROOT, "subsets", "%s_%s" % (site, pct))
        os.makedirs(os.path.join(dst, "sparse", "0"), exist_ok=True)
        os.makedirs(os.path.join(dst, "images"), exist_ok=True)
        os.makedirs(os.path.join(dst, "images_4"), exist_ok=True)
        shutil.copy2(os.path.join(cfg["src"], "sparse", "0", "cameras.txt"),
                     os.path.join(dst, "sparse", "0", "cameras.txt"))
        shutil.copy2(os.path.join(cfg["src"], "sparse", "0", "points3D.txt"),
                     os.path.join(dst, "sparse", "0", "points3D.txt"))
        lines = open(os.path.join(cfg["src"], "sparse", "0", "images.txt"),
                     encoding="utf-8").read().splitlines()
        out = []
        i = 0
        kept = 0
        while i < len(lines):
            line = lines[i]
            if line.startswith("#") or not line.strip():
                out.append(line)
                i += 1
                continue
            name = line.split()[-1]
            if name in keep:
                out.append(line)
                out.append(lines[i + 1])
                kept += 1
            i += 2
        with open(os.path.join(dst, "sparse", "0", "images.txt"), "w",
                  encoding="utf-8") as fh:
            fh.write("\n".join(out) + "\n")
        for name in subset:
            shutil.copy2(os.path.join(cfg["src"], "images", name),
                         os.path.join(dst, "images", name))
            shutil.copy2(os.path.join(cfg["src"], "images_4", name),
                         os.path.join(dst, "images_4", name))
        print("%s %s%%: %d photos listed in images.txt (%d records kept), "
              "folder %s" % (site, pct, count, kept, dst))
