"""Patch gsplat's simple_trainer.py to read the training seed from GSPLAT_SEED.

Replaces the stock set_random_seed(42 + local_rank) call with one that reads
the environment variable GSPLAT_SEED (default 42), so the seed can be set
per run (D11, O15). The file is copied to simple_trainer.py.orig first. The
script stops with an assertion if the stock line is not found exactly once,
for example if the file is already patched.

Run from the project root, with GSPLAT_ROOT set:

    python3 patches/patch_seed.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import os as _os
import shutil

ROOT = _os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = _os.environ.get("GSPLAT_ROOT", "")
p = GSPLAT_ROOT + "/src/examples/simple_trainer.py"
s = open(p, encoding="utf-8").read()
old = "set_random_seed(42 + local_rank)"
new = ("set_random_seed(int(__import__('os').environ.get('GSPLAT_SEED', "
       "'42')) + local_rank)  # Flinders Island: seed via env var, default 42")
assert s.count(old) == 1, "pattern count %d" % s.count(old)
shutil.copy2(p, p + ".orig")
open(p, "w", encoding="utf-8").write(s.replace(old, new))
print("patched seed; backup simple_trainer.py.orig")
