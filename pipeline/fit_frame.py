"""Fit the local-to-internal frame transform and convert the arch poses.

Fits a similarity transform (scale s, rotation R, translation t) that maps
the local COLMAP frame of the Stacky's Bight baseline to Metashape's internal
frame, using the centres of the 158 training cameras (Umeyama fit). It prints
the scale, the centre residuals and the orientation residuals. It then
converts the 8 arch camera poses (T1 to T4, at 2 m and 5 m targets) from the
local frame to the internal frame. The under-arch renders that used these
poses were dropped (O10), so these files are not used for the reported
results.

Reads:
    $FLINDERS_ROOT/baseline_158_images.txt
        (local frame, COLMAP world-to-camera)
    $FLINDERS_ROOT/native_transforms.csv
        (internal frame, Metashape camera-to-world)

Writes:
    $FLINDERS_ROOT/arch_internal_c2w.csv
        (camera-to-world 4x4 matrices, internal frame)
    $FLINDERS_ROOT/arch_local_w2c.csv
        (world-to-camera quaternions and translations, local frame)

Run from the project root (WSL, Python 3 with numpy):

    export FLINDERS_ROOT=/path/to/project_data
    python3 pipeline/fit_frame.py

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""
__author__ = "Mark Williams"

import csv
import os

import numpy as np

ROOT = os.environ["FLINDERS_ROOT"]
GSPLAT_ROOT = os.environ.get("GSPLAT_ROOT", "")

BASE = ROOT + "/baseline_158_images.txt"
NATIVE = ROOT + "/native_transforms.csv"
OUT_INT = ROOT + "/arch_internal_c2w.csv"
OUT_LOC = ROOT + "/arch_local_w2c.csv"


def quat_to_rot(w, x, y, z):
    """Return the 3x3 rotation matrix for a quaternion (w, x, y, z).

    The quaternion is normalised first, so it need not be unit length.
    """
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


# Baseline (local): centre C = -R^T t, camera-to-world rotation R^T
base = {}
lines = [line for line in open(BASE, encoding="utf-8")
         if line.strip() and not line.startswith("#")]
for i in range(0, len(lines), 2):
    p = lines[i].split()
    if len(p) < 10:
        continue
    R = quat_to_rot(*map(float, p[1:5]))
    t = np.array(list(map(float, p[5:8])))
    name = p[9].rsplit(".", 1)[0]
    base[name] = (-(R.T @ t), R.T)

# Native (internal): camera-to-world 4x4 from the CSV
native = {}
with open(NATIVE, encoding="utf-8") as fh:
    reader = csv.reader(fh)
    next(reader)
    for row in reader:
        M = np.array([float(v) for v in row[1:17]]).reshape(4, 4)
        native[row[0]] = (M[:3, 3], M[:3, :3])

names = sorted(set(base) & set(native))
print("matched training cameras:", len(names))
src = np.array([base[n][0] for n in names])   # local centres
dst = np.array([native[n][0] for n in names])  # internal centres

# Umeyama similarity fit (dst ~ s R src + t)
mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
S0, D0 = src - mu_s, dst - mu_d
U, sig, Vt = np.linalg.svd(D0.T @ S0 / len(src))
Dg = np.eye(3)
if np.linalg.det(U) * np.linalg.det(Vt) < 0:
    Dg[2, 2] = -1
R_s = U @ Dg @ Vt
var_s = (S0 ** 2).sum() / len(src)
s = (sig * np.diag(Dg)).sum() / var_s
t_s = mu_d - s * R_s @ mu_s

fit = s * (R_s @ src.T).T + t_s
res = np.linalg.norm(fit - dst, axis=1)
print("scale s = %.6f" % s)
print("centre residuals (m): RMS %.4f, max %.4f"
      % (np.sqrt((res ** 2).mean()), res.max()))

# Orientation check: native rotation should equal R_s * local camera-to-world
# rotation
angs = []
for n in names:
    pred = R_s @ base[n][1]
    act = native[n][1]
    rel = pred.T @ act
    cosv = np.clip((np.trace(rel) - 1) / 2, -1, 1)
    angs.append(np.degrees(np.arccos(cosv)))
angs = np.array(angs)
print("orientation residuals (deg): median %.4f, max %.4f"
      % (np.median(angs), angs.max()))

# Arch camera positions (local), each looking at its target
cams = [
    ((-12.66, 13.86, 4.49), (-13.08, 14.61, 6.30)),
    ((-12.02, 12.75, 1.78), (-13.08, 14.61, 6.30)),
    ((-1.72, 14.06, 8.80), (-1.07, 15.31, 10.22)),
    ((-2.70, 12.18, 6.68), (-1.07, 15.31, 10.22)),
    ((2.71, 13.20, 8.25), (3.03, 14.14, 9.99)),
    ((2.22, 11.79, 5.65), (3.03, 14.14, 9.99)),
    ((11.42, 12.97, 6.08), (12.04, 12.40, 7.90)),
    ((10.49, 13.83, 3.36), (12.04, 12.40, 7.90)),
]
labels = ["T1-2m", "T1-5m", "T2-2m", "T2-5m", "T3-2m", "T3-5m", "T4-2m",
          "T4-5m"]
z = np.array([0.0, 0.0, 1.0])
with open(OUT_INT, "w", newline="") as fi, \
        open(OUT_LOC, "w", newline="") as fl:
    wi, wl = csv.writer(fi), csv.writer(fl)
    wi.writerow(["label"] + ["m%d%d" % (r, c) for r in range(4)
                             for c in range(4)])
    wl.writerow(["label", "qw", "qx", "qy", "qz", "tx", "ty", "tz"])
    for lab, (cam, tgt) in zip(labels, cams):
        cam = np.array(cam)
        f = np.array(tgt) - cam
        f /= np.linalg.norm(f)
        r = np.cross(f, z)
        r /= np.linalg.norm(r)
        d = np.cross(f, r)
        # COLMAP camera axes: x right, y down, z forward
        R_c2w_loc = np.column_stack([r, d, f])
        # local world-to-camera for the splat (gsplat / COLMAP convention)
        R_w2c = R_c2w_loc.T
        t_w2c = -R_w2c @ cam
        # internal frame
        C_int = s * R_s @ cam + t_s
        R_int = R_s @ R_c2w_loc
        M = np.eye(4)
        M[:3, :3] = R_int
        M[:3, 3] = C_int
        wi.writerow([lab] + ["%.10f" % v for v in M.reshape(-1)])
        # quaternion for w2c (w, x, y, z) from the rotation matrix
        Rm = R_w2c
        tr = np.trace(Rm)
        if tr > 0:
            w = 0.5 * np.sqrt(1 + tr)
            x = (Rm[2, 1] - Rm[1, 2]) / (4 * w)
            y = (Rm[0, 2] - Rm[2, 0]) / (4 * w)
            zz = (Rm[1, 0] - Rm[0, 1]) / (4 * w)
        else:
            i = np.argmax(np.diag(Rm))
            if i == 0:
                x = 0.5 * np.sqrt(1 + Rm[0, 0] - Rm[1, 1] - Rm[2, 2])
                w = (Rm[2, 1] - Rm[1, 2]) / (4 * x)
                y = (Rm[0, 1] + Rm[1, 0]) / (4 * x)
                zz = (Rm[0, 2] + Rm[2, 0]) / (4 * x)
            elif i == 1:
                y = 0.5 * np.sqrt(1 + Rm[1, 1] - Rm[0, 0] - Rm[2, 2])
                w = (Rm[0, 2] - Rm[2, 0]) / (4 * y)
                x = (Rm[0, 1] + Rm[1, 0]) / (4 * y)
                zz = (Rm[1, 2] + Rm[2, 1]) / (4 * y)
            else:
                zz = 0.5 * np.sqrt(1 + Rm[2, 2] - Rm[0, 0] - Rm[1, 1])
                w = (Rm[1, 0] - Rm[0, 1]) / (4 * zz)
                x = (Rm[0, 2] + Rm[2, 0]) / (4 * zz)
                y = (Rm[1, 2] + Rm[2, 1]) / (4 * zz)
        wl.writerow([lab, "%.10f" % w, "%.10f" % x, "%.10f" % y,
                     "%.10f" % zz, "%.10f" % t_w2c[0], "%.10f" % t_w2c[1],
                     "%.10f" % t_w2c[2]])
print("wrote", OUT_INT, "and", OUT_LOC)
