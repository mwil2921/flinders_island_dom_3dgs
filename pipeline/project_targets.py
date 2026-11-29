"""List the Stacky's Bight training photos that see the T4 arch targets.

Projects three target points (T4, T4 cam2m and T4 cam5m) into every
training photo, using the poses in $FLINDERS_ROOT/baseline_158_images.txt
(the pose lines of the COLMAP images.txt). A photo counts as seeing a point
if the point is more than 0.5 m in front of the camera and inside the
frame. For each target, the six photos closest to the image centre are
printed. The intrinsics are fixed in the script (focal length 3717.3,
5620 x 4080 pixels, principal point at the centre); the calibrated
principal-point offsets are not used. Nothing is written.

Run from the project root:

    python3 pipeline/project_targets.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import os as _os

import numpy as np

ROOT = _os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = _os.environ.get("GSPLAT_ROOT", "")
F = 3717.3
W = 5620
H = 4080
CX = W / 2
CY = H / 2


def quat_to_matrix(w, x, y, z):
    """Convert a quaternion (w, x, y, z) to a 3 x 3 rotation matrix."""
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


L = [l for l in open(ROOT + '/baseline_158_images.txt')
     if l.strip() and not l.startswith('#')]
cams = []
for i in range(0, len(L), 2):
    p = L[i].split()
    if len(p) < 10:
        continue
    R = quat_to_matrix(*map(float, p[1:5]))
    t = np.array(list(map(float, p[5:8])))
    cams.append((p[9], R, t))
targets = {
    'T4': np.array([12.04, 12.40, 7.90]),
    'T4 cam2m': np.array([11.42, 12.97, 6.08]),
    'T4 cam5m': np.array([10.49, 13.83, 3.36]),
}
for name, X in targets.items():
    rows = []
    for n, R, t in cams:
        Xc = R @ X + t
        if Xc[2] <= 0.5:
            continue
        u = F * Xc[0] / Xc[2] + CX
        v = F * Xc[1] / Xc[2] + CY
        if 0 <= u < W and 0 <= v < H:
            off = np.hypot((u - CX) / W, (v - CY) / H)
            rows.append((off, n, u, v, Xc[2]))
    rows.sort()
    print('%s: %d training photos see it; closest to centre:'
          % (name, len(rows)))
    for r in rows[:6]:
        print('   %-28s u %6.0f v %6.0f depth %5.1f m'
              % (r[1], r[2], r[3], r[4]))
