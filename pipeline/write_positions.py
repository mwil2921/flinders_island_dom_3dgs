"""Write the Stacky's Bight arch camera positions to a CSV file.

Defines eight arch camera positions (T1 to T4, each at 2 m and 5 m) and the
target each camera looks at, in local coordinates. The part of fit_frame.py
above the marker '# Arch camera positions' is executed (its print calls
silenced) to obtain the transform s, R_s and t_s, and each camera position
is transformed into the model's internal frame. The script reads
$FLINDERS_ROOT/fit_frame.py and writes $FLINDERS_ROOT/arch_positions.csv
(label, target local x y z, camera local x y z, camera internal x y z),
and prints the CSV.

Run from the project root:

    python3 pipeline/write_positions.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import csv
import os as _os

import numpy as np

ROOT = _os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = _os.environ.get("GSPLAT_ROOT", "")
exec(open(ROOT + '/fit_frame.py').read().split(
    '# Arch camera positions')[0].replace(
    'print(', '(lambda *a,**k: None)('))

cams = [
    ('T1-2m', (-12.66, 13.86, 4.49), (-13.08, 14.61, 6.30)),
    ('T1-5m', (-12.02, 12.75, 1.78), (-13.08, 14.61, 6.30)),
    ('T2-2m', (-1.72, 14.06, 8.80), (-1.07, 15.31, 10.22)),
    ('T2-5m', (-2.70, 12.18, 6.68), (-1.07, 15.31, 10.22)),
    ('T3-2m', (2.71, 13.20, 8.25), (3.03, 14.14, 9.99)),
    ('T3-5m', (2.22, 11.79, 5.65), (3.03, 14.14, 9.99)),
    ('T4-2m', (11.42, 12.97, 6.08), (12.04, 12.40, 7.90)),
    ('T4-5m', (10.49, 13.83, 3.36), (12.04, 12.40, 7.90)),
]

with open(ROOT + '/arch_positions.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['label', 'target_local_x', 'target_local_y',
                'target_local_z', 'camera_local_x', 'camera_local_y',
                'camera_local_z', 'camera_internal_x', 'camera_internal_y',
                'camera_internal_z'])
    for lab, c, t in cams:
        c = np.array(c)
        ci = s * R_s @ c + t_s
        w.writerow([lab, *t, *c, *np.round(ci, 4)])
print(open(ROOT + '/arch_positions.csv').read())
