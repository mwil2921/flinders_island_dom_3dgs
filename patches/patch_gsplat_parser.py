"""Patch gsplat's COLMAP dataset loader so that test_every = 0 uses all photos.

Edits gsplat's src/examples/datasets/colmap.py in place. When test_every is
0, every photo is used for training and there is no internal test split.
The original file is copied to colmap.py.orig before the first change. If
the patch marker is already present, the script changes nothing.

Reads and writes:
    $GSPLAT_ROOT/src/examples/datasets/colmap.py
    $GSPLAT_ROOT/src/examples/datasets/colmap.py.orig (created once)

Run from the project root (WSL):

    export GSPLAT_ROOT=/path/to/gsplat
    python3 patches/patch_gsplat_parser.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""
__author__ = "Mark Williams"

import os
import shutil

ROOT = os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = os.environ.get("GSPLAT_ROOT", "")

P = GSPLAT_ROOT + "/src/examples/datasets/colmap.py"
BACKUP = P + ".orig"

OLD = '''        if split == "train":
            self.indices = indices[indices % self.parser.test_every != 0]
        else:
            self.indices = indices[indices % self.parser.test_every == 0]'''

NEW = '''        if self.parser.test_every == 0:
            # Patched (Flinders Island): test_every 0 trains on every
            # photo, with no internal test split.
            self.indices = indices if split == "train" else indices[:0]
        elif split == "train":
            self.indices = indices[indices % self.parser.test_every != 0]
        else:
            self.indices = indices[indices % self.parser.test_every == 0]'''

with open(P, encoding="utf-8") as fh:
    src = fh.read()

if "Patched (Flinders Island)" in src:
    print("already patched; nothing changed")
elif src.count(OLD) != 1:
    print("pattern found %d times; nothing changed" % src.count(OLD))
else:
    if not os.path.exists(BACKUP):
        shutil.copy2(P, BACKUP)
        print("backup written:", BACKUP)
    with open(P, "w", encoding="utf-8") as fh:
        fh.write(src.replace(OLD, NEW))
    print("patched:", P)
