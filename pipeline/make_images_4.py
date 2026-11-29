"""Create the images_4 folder that gsplat reads at data_factor 4.

Each photo in <data_dir>/images (.jpg, .jpeg or .png) is resized to one
quarter of its width and height with Lanczos resampling, and saved under
the same name in <data_dir>/images_4, which is created if needed. The
single argument is the site data directory. Run in WSL with the gsplat
environment's Python. A line giving the number of images written is
printed.

Run from the project root:

    python3 pipeline/make_images_4.py "$FLINDERS_ROOT/castle_100"

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import os
import sys

from PIL import Image

data_dir = sys.argv[1]
src_dir = os.path.join(data_dir, "images")
dst_dir = os.path.join(data_dir, "images_4")
os.makedirs(dst_dir, exist_ok=True)

count = 0
for name in sorted(os.listdir(src_dir)):
    if not name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    with Image.open(os.path.join(src_dir, name)) as im:
        w, h = im.size
        small = im.convert("RGB").resize((w // 4, h // 4), Image.LANCZOS)
        small.save(os.path.join(dst_dir, name), quality=95)
    count += 1

print("wrote %d images to %s" % (count, dst_dir))
