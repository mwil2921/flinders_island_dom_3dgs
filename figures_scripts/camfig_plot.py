"""Camera-position figure: plan and side views over the sparse point cloud.

For Castle Rock and Stacky's Bight, draws the georeferenced camera
positions and viewing directions over the sparse point cloud: a plan view
and a side view along the scene's shorter horizontal axis. Training cameras
are drawn in blue. Held-out cameras (every tenth image, image number
divisible by 10) are drawn in orange. Stray points outside the 0.5 to 99.5
percentile box are trimmed, and the point cloud is subsampled to 40,000
points for drawing. It reads DATA_DIR/castle.npz and DATA_DIR/stackys.npz
from camfig_data.py, and writes <OUT>.png at 300 dpi and <OUT>.pdf, where
OUT is the second argument given without an extension. The optional third
argument is the height axis label, which defaults to "Ellipsoidal height,
GDA2020 (m)".

Run from the project root:

    python figures_scripts/camfig_plot.py npz_dir Fig_camera_positions

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

DATA_DIR = sys.argv[1]
OUT = sys.argv[2]
HLABEL = sys.argv[3] if len(sys.argv) > 3 else "Ellipsoidal height, GDA2020 (m)"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
TRAIN, HELD = "#1f3a5f", "#d9480f"
SITES = [("castle", "Castle Rock", None),
         ("stackys", "Stacky's Bight", None)]

fig = plt.figure(figsize=(7.2, 6.8), layout="constrained")
subfigs = fig.subfigures(2, 1, hspace=0.04)
axes = np.array([sf.subplots(1, 2, width_ratios=[1, 1.25])
                 for sf in subfigs])
for sf, (_, name, _) in zip(subfigs, SITES):
    sf.suptitle(name, fontsize=9.5, fontweight="bold")
rng = np.random.default_rng(1)

for r, (key, title, label_id) in enumerate(SITES):
    z = np.load(f"{DATA_DIR}/{key}.npz")
    idx, cam, view = z["idx"], z["C"], z["V"]
    pts, rgb = z["P"], z["rgb"] / 255.0
    # trim stray points
    lo, hi = np.percentile(pts, 0.5, axis=0), np.percentile(pts, 99.5, axis=0)
    keep = np.all((pts >= lo) & (pts <= hi), axis=1)
    pts, rgb = pts[keep], rgb[keep]
    if len(pts) > 40000:
        s = rng.choice(len(pts), 40000, replace=False)
        pts, rgb = pts[s], rgb[s]
    # plot relative to a round-number origin; tick labels add it back, so
    # axes read in MGA55 metres
    origin = np.floor(np.minimum(pts[:, :2].min(0), cam[:, :2].min(0)) / 10) * 10
    pts_rel, cam_rel = pts[:, :2] - origin, cam[:, :2] - origin
    held = idx % 10 == 0
    ext = np.ptp(np.vstack([pts_rel, cam_rel]), axis=0).max()
    arrow_len = 0.06 * ext  # length of view-direction ticks

    # ---- plan view
    ax = axes[r, 0]
    ax.scatter(pts_rel[:, 0], pts_rel[:, 1], c=rgb, s=0.4, lw=0, alpha=0.55,
               rasterized=True)
    for m, col, zo in [(~held, TRAIN, 3), (held, HELD, 4)]:
        vh = view[m, :2]
        ax.plot(np.c_[cam_rel[m, 0], cam_rel[m, 0] + arrow_len * vh[:, 0]].T,
                np.c_[cam_rel[m, 1], cam_rel[m, 1] + arrow_len * vh[:, 1]].T,
                color=col, lw=0.6, zorder=zo)
        ax.scatter(cam_rel[m, 0], cam_rel[m, 1],
                   s=9 if col == HELD else 5, color=col, zorder=zo + 1, lw=0)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _, ox=origin[0]: f"{v + ox:.0f}"))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _, oy=origin[1]: f"{v + oy:.0f}"))
    ax.set_title(("(a)" if r == 0 else "(c)") + " plan view", loc="left",
                 fontsize=8.5, fontweight="bold")
    # north arrow
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.annotate("N", xy=(x1 - 0.06 * (x1 - x0), y1 - 0.05 * (y1 - y0)),
                xytext=(x1 - 0.06 * (x1 - x0), y1 - 0.18 * (y1 - y0)),
                ha="center", va="center", fontsize=8, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8))

    # ---- side view, looking along the scene's shorter horizontal axis
    centre = pts_rel.mean(0)
    xy = pts_rel - centre
    w, vecs = np.linalg.eigh(np.cov(xy.T))
    a = vecs[:, np.argmax(w)]
    if a[0] < 0:
        a = -a
    # bearing we look toward (perpendicular, to the left of a)
    look = np.degrees(np.arctan2(-a[0], a[1])) % 360
    ps, cs = (pts_rel - centre) @ a, (cam_rel - centre) @ a
    off = min(ps.min(), cs.min())
    ps, cs = ps - off, cs - off
    va = view[:, :2] @ a
    ax = axes[r, 1]
    # far points first
    order = np.argsort(-(pts_rel - centre) @ np.array([-a[1], a[0]]))
    ax.scatter(ps[order], pts[order, 2], c=rgb[order], s=0.4, lw=0,
               alpha=0.55, rasterized=True)
    for m, col, zo in [(~held, TRAIN, 3), (held, HELD, 4)]:
        ax.plot(np.c_[cs[m], cs[m] + arrow_len * va[m]].T,
                np.c_[cam[m, 2], cam[m, 2] + arrow_len * view[m, 2]].T,
                color=col, lw=0.6, zorder=zo)
        ax.scatter(cs[m], cam[m, 2], s=9 if col == HELD else 5, color=col,
                   zorder=zo + 1, lw=0)
    ax.set_xlim(max(0, cs.min() - 15), cs.max() + 15)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Distance along section (m), looking {look:.0f}°")
    ax.set_ylabel(HLABEL)
    ax.set_title(("(b)" if r == 0 else "(d)") + " side view", loc="left",
                 fontsize=8.5, fontweight="bold")
    if label_id is not None:
        k = np.where(idx == label_id)[0][0]
        for axx, (x, y) in [(axes[r, 0], cam_rel[k]),
                            (ax, (cs[k], cam[k, 2]))]:
            axx.annotate(f"{label_id:04d}", xy=(x, y), xytext=(6, 6),
                         textcoords="offset points", fontsize=7, color=HELD,
                         fontweight="bold")
    for axx in axes[r]:
        axx.tick_params(labelsize=7)
        for sp in ("top", "right"):
            axx.spines[sp].set_visible(False)

handles = [Line2D([], [], marker="o", color=TRAIN, ms=3.5, lw=0.8,
                  label="Training photograph (camera and view direction)"),
           Line2D([], [], marker="o", color=HELD, ms=4.5, lw=0.8,
                  label="Held-out test photograph (every tenth)")]
fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False,
           fontsize=7.5)
fig.savefig(OUT + ".png", dpi=300)
fig.savefig(OUT + ".pdf")
print("saved")
