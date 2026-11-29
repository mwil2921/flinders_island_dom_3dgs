"""Georeference COLMAP poses and sparse points for the camera-position figure.

For each site, fits a similarity transform (Umeyama, 1991) from the COLMAP
camera centres to the drone's logged (MRK) positions, then writes the
georeferenced arrays for camfig_plot.py. The MRK positions (labelled WGS 84)
are treated as ITRF2014 at the observation epoch and moved to GDA2020 with
the time-dependent ITRF2014 -> GDA2020 transformation, then to GDA2020 /
MGA zone 55 (EPSG:7855). Heights stay GDA2020 ellipsoidal unless a geoid
separation N (AUSGeoid2020, metres) is given per site in GEOID_N, in which
case AHD = h - N. GEOID_N is None for both sites, so heights are ellipsoidal.

It reads, under FLINDERS_FIELD_DATA, the folders "Castle Rock" (84 images)
and "StackysBight" (158 images). For each site it reads
gsplat_input/sparse/0/images.txt and points3D.txt, and the DJI_*/*.MRK drone
log (tab-separated; column 0 is the image number, columns 6 to 8 are
latitude, longitude and height). It writes castle.npz and stackys.npz to
the directory given as the first argument, holding idx (sorted image
numbers), C (camera centres, MGA55 metres), V (viewing directions), P
(sparse points, MGA55 metres), rgb (point colours, 0 to 255) and res
(distance from each fitted camera centre to its MRK position, m). The fit
scale, RMS residual, camera height range and point height percentiles are
printed to standard output. FLINDERS_FIELD_DATA (the folder that holds the
two site folders) is required.

Run from the project root:

    FLINDERS_FIELD_DATA=/path/to/field_data python3 figures_scripts/camfig_data.py OUTDIR

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import glob
import os
import re
import sys

import numpy as np
from pyproj import Transformer

BASE = os.path.join(os.environ["FLINDERS_FIELD_DATA"], "")
SITES = {"castle": ("Castle Rock", 84, 2025.946),
         "stackys": ("StackysBight", 158, 2025.949)}
# AUSGeoid2020 N per site; None keeps ellipsoidal heights
GEOID_N = {"castle": None, "stackys": None}
OUT = sys.argv[1]
# ITRF2014 3D -> GDA2020 3D
to_gda = Transformer.from_crs("EPSG:7912", "EPSG:7843", always_xy=True)
# GDA2020 -> MGA zone 55
to_mga = Transformer.from_crs("EPSG:7844", "EPSG:7855", always_xy=True)


def qrot(qw, qx, qy, qz):
    """Return the 3 x 3 rotation matrix for a quaternion in COLMAP order."""
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),
         2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz),
         2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw),
         1 - 2 * (qx * qx + qy * qy)],
    ])


def umeyama(src, dst):
    """Fit the least-squares similarity transform dst ~ c * R @ src + t.

    Uses the Umeyama (1991) method. Returns the scale c, the rotation R and
    the translation t.
    """
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    U, S, Vt = np.linalg.svd(d0.T @ s0 / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    c = np.trace(np.diag(S) @ D) / (s0 ** 2).sum(1).mean()
    t = md - c * R @ ms
    return c, R, t


for key, (folder, n, epoch) in SITES.items():
    sparse = BASE + folder + "/gsplat_input/sparse/0/"
    names, cam_c, cam_v = [], [], []
    lines = [line for line in open(sparse + "images.txt")
             if not line.startswith("#")]
    for line in lines[0::2]:
        p = line.split()
        rot = qrot(*map(float, p[1:5]))
        trans = np.array(list(map(float, p[5:8])))
        names.append(p[9])
        cam_c.append(-rot.T @ trans)
        cam_v.append(rot.T @ np.array([0, 0, 1.0]))
    cam_c, cam_v = np.array(cam_c), np.array(cam_v)
    idx = np.array([int(re.search(r"_(\d{4})_D", s).group(1))
                    for s in names])
    order = np.argsort(idx)
    idx, cam_c, cam_v = idx[order], cam_c[order], cam_v[order]

    mrk = glob.glob(BASE + folder + "/DJI_*/*.MRK")[0]
    geo = {}
    for line in open(mrk):
        f = line.split("\t")
        lat = float(f[6].split(",")[0])
        lon = float(f[7].split(",")[0])
        h = float(f[8].split(",")[0])
        glon, glat, gh, _ = to_gda.transform(lon, lat, h, epoch)
        e, nn = to_mga.transform(glon, glat)
        geo[int(f[0])] = (e, nn, gh - (GEOID_N[key] or 0.0))
    geo_pos = np.array([geo[i] for i in idx])

    s, rot, t = umeyama(cam_c, geo_pos)
    cam_g = (s * (rot @ cam_c.T)).T + t
    res = np.linalg.norm(cam_g - geo_pos, axis=1)
    view_g = (rot @ cam_v.T).T

    pts, rgb = [], []
    for line in open(sparse + "points3D.txt"):
        if line.startswith("#"):
            continue
        p = line.split()
        pts.append(list(map(float, p[1:4])))
        rgb.append(list(map(int, p[4:7])))
    pts_g = (s * (rot @ np.array(pts).T)).T + t
    print(key, "cams", len(cam_c), "scale %.4f" % s,
          "fit RMS %.3f m, max %.3f m" % (np.sqrt((res ** 2).mean()),
                                          res.max()),
          "points", len(pts_g),
          "cam height range %.1f-%.1f" % (cam_g[:, 2].min(),
                                          cam_g[:, 2].max()),
          "pts z p1/p99 %.1f/%.1f" % tuple(
              np.percentile(pts_g[:, 2], [1, 99])))
    np.savez(OUT + "/" + key + ".npz", idx=idx, C=cam_g, V=view_g,
             P=pts_g, rgb=np.array(rgb), res=res)
