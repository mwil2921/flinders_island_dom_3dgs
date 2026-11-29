"""Workflow figure, multi-panel journal style.

Framed panels with letters at top right, site photos and real renders.
Draws a three-panel workflow figure on a 72 x 60 unit canvas (1 unit =
0.1 inch, so the figure is 7.2 x 6.0 inches): (a) images and camera poses
with every tenth image withheld, (b) reconstruction from the training
images for nested 100, 50 and 25% subsets, and (c) evaluation on the
withheld views, with fidelity, coverage and sensitivity panels. The panel
images are placed by hand. The sensitivity chart is a schematic with fixed
illustrative points, not measured values.

The second argument is a directory path ending in a slash, because files
are joined to it by string concatenation. It must contain ref_0010.jpg,
mesh_0010.jpg and splat_0010.jpg (1405 x 1020), diff_0010.png (difference
map) and cov_0080.png (coverage mask). The first argument is the output
base name: <OUT>.png at 300 dpi and <OUT>.pdf are written.

Run from the project root:

    python figures_scripts/workflow_fig.py Fig_workflow photos/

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
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

OUT, PH = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8,
                     "mathtext.fontset": "stix"})
W, H = 72.0, 60.0
fig = plt.figure(figsize=(W / 10, H / 10))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

INK = "#111111"
# plasma 0.0, 0.82, 0.3, 0.56
NAVY, ORANGE, TEAL, PURPLE, GREY = (
    "#0d0887", "#fdae32", "#8f0da4", "#9c404d", "#5b6470")
TINT = {NAVY: "#e0dfef", ORANGE: "#fff4e4", TEAL: "#f0e0f3",
        PURPLE: "#faebed", GREY: "#f2f3f5"}
TS, BS, SS = 10, 8.2, 7.4   # title, body, small sizes


def img_ax(x0, y0, w, h, path, crop_aspect=None, frame=INK, fx=0.5, fy=0.5):
    """Place an image in a new axes, with positions in canvas units.

    If crop_aspect is given, the image is first centre-cropped to that
    width/height ratio, using fx and fy as the crop position.
    """
    im = Image.open(path).convert("RGB")
    if crop_aspect:
        iw, ih = im.size
        if iw / ih > crop_aspect:
            nw = int(ih * crop_aspect)
            left = int((iw - nw) * fx)
            im = im.crop((left, 0, left + nw, ih))
        else:
            nh = int(iw / crop_aspect)
            t = int((ih - nh) * fy)
            im = im.crop((0, t, iw, t + nh))
    a = fig.add_axes([x0 / W, y0 / H, w / W, h / H])
    a.imshow(np.asarray(im))
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_linewidth(0.6)
        s.set_color(frame)
    return a


def panel(x0, y0, x1, y1, letter, title):
    """Draw a framed panel with a letter at top right and a centred title."""
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.1,
                           ec=INK))
    ax.text(x1 - 1.0, y1 - 0.8, letter, ha="right", va="top", fontsize=13,
            fontweight="bold")
    ax.text((x0 + x1) / 2, y1 - 1.0, title, ha="center", va="top",
            fontsize=TS + 1)


def box(cx, cy, w, h, title, body=None, col=GREY, ls="-", fill=None,
        tcol=None, tsize=BS + 0.6):
    """Draw a rounded box with a title and an optional body text.

    Without body, the title is centred in the box. The edge colour col also
    selects the default tint from TINT.
    """
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.9",
        lw=1.3, ec=col, fc=fill if fill else TINT.get(col, "white"), ls=ls))
    if body is None:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=tsize,
                color=tcol or INK, linespacing=1.15)
    else:
        ax.text(cx, cy + h / 2 - 1.0, title, ha="center", va="top",
                fontsize=tsize, color=tcol or col)
        ax.text(cx, cy + h / 2 - 3.3, body, ha="center", va="top",
                fontsize=BS, color=INK, linespacing=1.25)


def arrow(x0, y0, x1, y1, col=INK, ls="-", lw=1.1, rad=0.0):
    """Draw an arrow between two points given in canvas units."""
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls,
                                mutation_scale=9, shrinkA=0, shrinkB=0,
                                connectionstyle=f"arc3,rad={rad}"))


# ---------------- c: acquisition and split -----------------
panel(0, 28, 27, 60, "(a)", "Images and camera poses")
box(13.5, 52.6, 22, 4.2, "Drone images, one flight per site")
arrow(13.5, 50.5, 13.5, 48.6)
box(13.5, 45.4, 22, 6.2, "Camera alignment",
    "all images, one set of poses\nshared by both methods", col=GREY,
    tcol=INK)
arrow(13.5, 42.3, 13.5, 40.4)
ax.text(13.5, 39.6, "Every tenth image withheld", ha="center", va="top",
        fontsize=BS + 0.6)
# image strip: 20 tiles, every tenth orange
n, tw, gap = 20, 0.92, 0.12
x = 13.5 - (n * tw + (n - 1) * gap) / 2
for i in range(1, n + 1):
    c = ORANGE if i % 10 == 0 else NAVY
    ax.add_patch(Rectangle((x, 34.6), tw, tw * 1.35, fc=c, ec="white",
                           lw=0.3))
    x += tw + gap
ax.text(13.5, 33.6, "images in filename order", ha="center", va="top",
        fontsize=SS, style="italic", color=GREY)
for (yy, c, lab) in [(31.0, NAVY, "Training"), (29.4, ORANGE, "Withheld")]:
    ax.add_patch(Rectangle((4.0, yy - 0.55), 1.1, 1.1, fc=c, ec="none"))
    ax.text(5.8, yy, lab, ha="left", va="center", fontsize=BS)

# ---------------- d: reconstruction -----------------
panel(27, 28, 72, 60, "(b)", "Reconstruction from the training images")
# nested subsets graphic
cx, cy = 34.6, 47.4
for s, lab in [(10.0, "100%"), (7.0, "50%"), (4.4, "25%")]:
    ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s,
                           fc=TINT[NAVY] if s == 10 else "white", ec=NAVY,
                           lw=1.0))
    ax.text(cx - s / 2 + 0.35, cy + s / 2 - 0.35, lab, ha="left", va="top",
            fontsize=SS - 0.2, color=NAVY)
ax.text(cx, cy - 6.0, "Nested image subsets", ha="center", va="top",
        fontsize=BS + 0.6, color=INK)
ax.text(cx, cy - 7.7, "one fixed shuffle;\nsame images for\nboth methods",
        ha="center", va="top", fontsize=BS, color=INK, linespacing=1.25)
# two method columns
mx, sx = 48.0, 63.2
box(mx, 47.6, 13.4, 9.6, "Photogrammetric mesh",
    "depth maps,\ntextured mesh\nsame settings\nat every size", col=GREY,
    tcol=INK)
box(sx, 47.6, 13.4, 9.6, "Gaussian splat",
    "MCMC densification\n30,000 steps\n1,000,000 Gaussians", col=GREY,
    tcol=INK)
box(sx, 36.4, 13.4, 6.4, "Repeat run",
    "second random seed,\n100% sets only", col=GREY, ls=(0, (3, 2)),
    fill="white", tcol=INK, tsize=BS + 0.2)
arrow(sx, 39.7, sx, 42.7, ls=(0, (3, 2)))
box(mx, 36.4, 13.4, 6.4, "Shared poses",
    "withheld views rendered\nfrom the same poses", col=GREY, fill="white",
    tcol=INK, tsize=BS + 0.2)
# arrows from subsets to both methods
bus = 54.6
ax.plot([cx, cx, sx], [cy + 5.0, bus, bus], color=INK, lw=1.1)
arrow(mx, bus, mx, 52.5)
arrow(sx, bus, sx, 52.5)
# c -> d
ax.plot([11.6, 25.4, 25.4], [31.0, 31.0, cy], color=INK, lw=1.1)
arrow(25.4, cy, cx - 5.0, cy)

# ---------------- e: evaluation -----------------
panel(0, 0, 72, 28, "(c)", "Evaluation on the withheld views")
tw_, th_ = 11.6, 11.6 * 1020 / 1405
y0 = 9.4
labs = [("Reference image", INK, "ref_0010.jpg"),
        ("Mesh render", INK, "mesh_0010.jpg"),
        ("Splat render", INK, "splat_0010.jpg")]
for k, (lab, c, f) in enumerate(labs):
    x0 = 1.4 + k * (tw_ + 0.9)
    img_ax(x0, y0, tw_, th_, PH + f, frame=GREY)
    ax.text(x0 + tw_ / 2, y0 + th_ + 0.9, lab, ha="center", va="center",
            fontsize=BS + 0.6, color=c)
ax.text(1.4 + (3 * tw_ + 1.8) / 2, 7.4,
        "Example: Stacky's Bight, withheld image 0010",
        ha="center", va="center", fontsize=SS, style="italic", color=GREY)
ax.text(1.4 + (3 * tw_ + 1.8) / 2, 3.6,
        "Scored for every withheld image, at every subset size",
        ha="center", va="center", fontsize=BS)
xm = 1.4 + 3 * tw_ + 1.8 + 0.7
arrow(xm, y0 + th_ / 2, xm + 1.3, y0 + th_ / 2)


def metric_box(cx, title, col, text, cap, fill="white", tcol=None):
    """Draw a tall metric box with a title, a text block and a caption."""
    top, bot, w = 23.6, 2.4, 9.6
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, bot), w, top - bot,
        boxstyle="round,pad=0,rounding_size=0.9", lw=1.4, ec=col, fc=fill))
    ax.text(cx, top - 1.2, title, ha="center", va="top",
            fontsize=BS + 1.4, color=tcol or col)
    ax.text(cx, top - 4.4, text, ha="center", va="top", fontsize=BS - 0.2,
            linespacing=1.18)
    ax.text(cx, bot + 1.0, cap, ha="center", va="bottom", fontsize=SS - 0.6,
            style="italic", color=GREY)


iw, ih = 8.2, 8.2 * 508 / 700
iy = 5.0
# Fidelity
fx_ = xm + 6.6
metric_box(fx_, "Fidelity", GREY,
           "PSNR and SSIM on\npixels covered by\nboth; LPIPS on\nthe full frame",
           "reference − render", fill=TINT[GREY], tcol=INK)
img_ax(fx_ - iw / 2, iy, iw, ih, PH + "diff_0010.png", frame=GREY)
# Coverage
cx_ = xm + 16.8
metric_box(cx_, "Coverage", GREY,
           "Share of each\nwithheld view\ncovered by\nthe mesh",
           "coverage mask", fill=TINT[GREY], tcol=INK)
img_ax(cx_ - iw / 2, iy, iw, ih, PH + "cov_0080.png", frame=GREY)
# Sensitivity: schematic chart, no values
sx_ = xm + 27.0
metric_box(sx_, "Sensitivity", GREY,
           "Change with 100,\n50 and 25% of the\nimages, against\nrun-to-run variation",
           "", fill=TINT[GREY], tcol=INK)
ca = fig.add_axes([(sx_ - iw / 2 + 1.3) / W, (iy + 1.2) / H,
                   (iw - 1.3) / W, (ih - 1.2) / H])
ca.set_ylabel("fidelity", fontsize=SS - 1.2, labelpad=1.5)
ca.set_xlabel("training subset", fontsize=SS - 1.2, labelpad=1.0)
xs = np.array([25, 50, 100])
ys = np.array([0.55, 0.78, 0.9])
ym = np.array([0.3, 0.36, 0.38])
ca.plot(xs, ys, "-o", color=PURPLE, ms=2.6, lw=1.1)
ca.plot(xs, ym, "-o", color=TEAL, ms=2.6, lw=1.1)
ca.set_xlim(15, 110)
ca.set_ylim(0.1, 1.05)
ca.set_xticks(xs)
ca.set_xticklabels(["25", "50", "100%"], fontsize=SS - 1.6)
ca.set_yticks([])
ca.tick_params(length=1.5, pad=1)
for sp in ("top", "right"):
    ca.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ca.spines[sp].set_linewidth(0.6)

fig.savefig(OUT + ".png", dpi=300)
fig.savefig(OUT + ".pdf", dpi=300)
print("saved")
