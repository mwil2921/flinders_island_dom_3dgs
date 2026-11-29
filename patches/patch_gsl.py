"""Patch export_gsl.py to colour in-text citations and set the reference list.

Edits the Word export script $FLINDERS_ROOT/export_gsl.py in place. Two
changes are made:

1. In-text citations (author and year patterns) are coloured blue (#417FF9,
   Zhangjiajie style). A CITE regex and an add_plain helper are added, and
   RGBColor is imported.
2. The refs list is replaced with the full reference list of the paper.

The script makes no backup. It has no guard against a second run: the
citation step then finds nothing to replace, and the reference step rewrites
the same block.

Reads and writes:
    $FLINDERS_ROOT/export_gsl.py

Run from the project root (WSL):

    export FLINDERS_ROOT=/path/to/project_data
    python3 patches/patch_gsl.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""
__author__ = "Mark Williams"

import os
import re

ROOT = os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = os.environ.get("GSPLAT_ROOT", "")

p = ROOT + "/export_gsl.py"
s = open(p, encoding="utf-8").read()

# 1. Blue in-text citations (Zhangjiajie style, #417FF9)
s = s.replace(
    "def add_runs(par, text):\n    for part in TOKEN.split(clean(text)):",
'''CITE = re.compile(
    r"\\(?[A-Z][A-Za-z\\-]+(?: et al\\.| and [A-Z][A-Za-z\\-]+) "
    r"\\d{4}[a-z]?\\)?")
BLUE = RGBColor(0x41, 0x7F, 0xF9)


def add_runs(par, text):
    pos = 0
    for m in CITE.finditer(clean(text)):
        add_plain(par, clean(text)[pos:m.start()])
        r = par.add_run(m.group(0))
        r.font.color.rgb = BLUE
        pos = m.end()
    add_plain(par, clean(text)[pos:])


def add_plain(par, text):
    for part in TOKEN.split(text):''')
s = s.replace("from docx.shared import Cm, Pt",
              "from docx.shared import Cm, Pt, RGBColor")

# 2. Full reference list
start = s.index("refs = [")
end = s.index("for r in refs:")
new_refs = '''refs = [
    "Kerbl, B., Kopanas, G., Leimkühler, T. and Drettakis, G. 2023. "
    "3D Gaussian splatting for real-time radiance field rendering. "
    "*ACM Transactions on Graphics*, 42, https://doi.org/10.1145/3592433",
    "Kheradmand, S., Rebain, D., Sharma, G., Sun, W., Tseng, Y.-C., "
    "Isack, H., Kar, A., Tagliasacchi, A. and Yi, K.M. 2024. "
    "3D Gaussian splatting as Markov chain Monte Carlo. "
    "*Advances in Neural Information Processing Systems*, 37, "
    "arXiv:2404.09591.",
    "Wang, Z., Bovik, A.C., Sheikh, H.R. and Simoncelli, E.P. 2004. "
    "Image quality assessment: from error visibility to structural "
    "similarity. *IEEE Transactions on Image Processing*, 13, 600–612, "
    "https://doi.org/10.1109/TIP.2003.819861",
    "Williams, M.A., Tronti, G., Sartori Peruzzo, R., "
    "García-Rodríguez, M., Fazio, E., Zucali, M. and Bollati, I.M. 2025. "
    "Geoscience popularisation in Geoparks: a common workflow for "
    "digital outcrop modelling. *Computers & Geosciences*, 201, 105945, "
    "https://doi.org/10.1016/j.cageo.2025.105945",
    "Ye, V., Li, R., Kerr, J., Turkulainen, M., Yi, B., Pan, Z., "
    "Seiskari, O., Ye, J., Hu, J., Tancik, M. and Kanazawa, A. 2025. "
    "gsplat: an open-source library for Gaussian splatting. "
    "*Journal of Machine Learning Research*, 26, 1–17, "
    "arXiv:2409.06765.",
    "Zhang, R., Isola, P., Efros, A.A., Shechtman, E. and Wang, O. "
    "2018. The unreasonable effectiveness of deep features as a "
    "perceptual metric. *Proceedings of the IEEE Conference on "
    "Computer Vision and Pattern Recognition*, 586–595, "
    "arXiv:1801.03924.",
]
'''
s = s[:start] + new_refs + s[end:]
open(p, "w", encoding="utf-8").write(s)
print("patched")
