"""Move the legend of make_results_figure.py to the top of the figure.

Edits $FLINDERS_ROOT/make_results_figure.py in place with two string
replacements: the legend moves from the lower centre to the upper centre,
and the tight-layout rectangle changes to leave room for it. A replacement
does nothing if its text is not found, and "patched" is printed either way.
The original file is not backed up.

Run from the project root:

    python3 patches/patch_fig.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import os as _os

ROOT = _os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = _os.environ.get("GSPLAT_ROOT", "")
p = ROOT + "/make_results_figure.py"
s = open(p).read()
s = s.replace(
    'fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)',
    'fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=4, fontsize=9, frameon=False)')
s = s.replace('fig.tight_layout(rect=[0, 0.08, 1, 0.94])',
              'fig.tight_layout(rect=[0, 0.03, 1, 0.84])')
open(p, "w").write(s)
print("patched")
