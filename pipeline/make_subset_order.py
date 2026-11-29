"""Save the seed-1 shuffled training-photo order for each site (D7).

For each site, the photo names are the last field of the lines of
$FLINDERS_ROOT/<site>_100/sparse/0/images.txt that end in .jpg or .jpeg.
The names are sorted, then shuffled once with numpy's default_rng(1). The
50% subset is the first ceil(n / 2) names of that order and the 25% subset
is the first ceil(n / 4), so the 25% subset lies inside the 50% subset.
The order is written to $FLINDERS_ROOT/castle_subset_order.txt and
$FLINDERS_ROOT/stackys_subset_order.txt: two header lines, then one
tab-separated line per photo (position and name). A summary is printed for
each site. Run in WSL with the gsplat venv's Python.

Run from the project root:

    python3 pipeline/make_subset_order.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import math
import os as _os

import numpy as np

ROOT = _os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = _os.environ.get("GSPLAT_ROOT", "")
# D7: sort the training photos by filename, shuffle once with seed 1, save the shuffled order.
# The 50% subset is the first ceil(n/2) of the order; the 25% subset is the first ceil(n/4).

SITES = {
    "CastleRock": ROOT + "/castle_100/sparse/0/images.txt",
    "StackysBight": ROOT + "/stackys_100/sparse/0/images.txt",
}
OUTS = {
    "CastleRock": ROOT + "/castle_subset_order.txt",
    "StackysBight": ROOT + "/stackys_subset_order.txt",
}

for site, path in SITES.items():
    names = sorted(
        line.split()[-1] for line in open(path, encoding="utf-8")
        if line.strip() and not line.startswith("#")
        and line.split()[-1].lower().endswith((".jpg", ".jpeg")))
    rng = np.random.default_rng(1)
    order = [names[i] for i in rng.permutation(len(names))]
    n50 = math.ceil(len(order) / 2)
    n25 = math.ceil(len(order) / 4)
    with open(OUTS[site], "w", encoding="utf-8") as fh:
        fh.write("# %s: %d training photos, shuffled order (seed 1, D7)\n"
                 % (site, len(order)))
        fh.write("# 50%% subset = first %d lines; 25%% subset = first %d lines\n"
                 % (n50, n25))
        for i, n in enumerate(order, start=1):
            fh.write("%d\t%s\n" % (i, n))
    print("%s: %d photos; 50%% = %d; 25%% = %d; saved %s"
          % (site, len(order), n50, n25, OUTS[site]))
    print("   first 5 in 25%% subset: %s" % ", ".join(order[:5]))
